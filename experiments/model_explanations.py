"""Reproduce the real day-90 pair explanation without training or score tuning."""
import argparse
import hashlib
import io
import json
from time import monotonic
from pathlib import Path

import numpy as np
import pandas as pd

from deploy.inference.adapter import csv_digest
from deploy.inference.codebook import Codebook
from deploy.inference.pair_explanation import explain_pair, traffic_summary, group_labels


def observation(adapter, processed, window="test_day90", sample_size=None):
    processed = Path(processed)
    flows = pd.read_csv(processed / "flows" / f"{window}.csv", nrows=50000,
                        dtype={name: "string" for name in ("src", "dst", "proto", "src_port", "dst_port")})
    cohort = set(adapter.hosts)
    flows = flows[flows.src.isin(cohort) & flows.dst.isin(cohort)]
    counts = pd.concat([flows.src, flows.dst]).value_counts()
    population = set(counts.head(120).index)
    flows = flows[flows.src.isin(population) & flows.dst.isin(population)]
    flows = (flows.sample(n=min(sample_size, len(flows)), random_state=0).sort_index()
             if sample_size is not None else flows.head(10000))
    return flows.to_csv(index=False)


def select_pair(adapter, prepared):
    items = adapter.infer(prepared)
    def richness(item):
        summary = traffic_summary(prepared[0], item["id"])
        return sum(row["flows"] > 0 for row in summary), sum(row["flows"] for row in summary), item["id"]
    first = max(items, key=richness)
    def cosine(row):
        return float(np.dot(first["v"], row["v"]) / (first["norm"] * row["norm"]))
    second = sorted((row for row in items if row["id"] != first["id"]),
                    key=lambda row: (-cosine(row), row["id"]))[0]
    return first["id"], second["id"]


def annotate(result, csv, window="test_day90", sample_size=None, provided=False):
    result["input_sha256"] = csv_digest(csv)
    flows = pd.read_csv(io.StringIO(csv))
    start, end = float(flows.ts.min()), float((flows.ts + flows.duration).max())
    result["data_window"] = {"window": window, "days": list(range(int(start // 86400) + 1, int(end // 86400) + 2)),
                             "start": start, "end": end, "flows": len(flows),
                             "scope": "first 50000 records; source-cohort endpoints; top 120 observed hosts; "
                                      + (f"uniform sample of at most {sample_size} flows, seed 0" if sample_size else "first at most 10000 retained flows")
                                      + "; illustrative slice, not the full benchmark hour"}
    if provided:
        result["data_window"]["scope"] = "explicit CSV observation; no further sampling in this command; not a full benchmark hour"
    if len(result["data_window"]["days"]) == 1:
        result["data_window"]["day"] = result["data_window"]["days"][0]
    result.pop("sha256", None)
    result["sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return result


def _summary(pairs):
    summary = {}
    for grouping in ("protocol", "service"):
        rows = [pair["groupings"][grouping] for pair in pairs]
        summary[grouping] = {"seconds": sum(row["seconds"] for row in rows),
            "model_calls": sum(row["model_calls"] for row in rows),
            "active_groups": float(np.mean([row["active_groups"] for row in rows])) if rows else 0.,
            "labels": group_labels(grouping), "mean_absolute_contributions": {
                name: np.mean([[abs(item["value"]) for item in row["outputs"][name]["contributions"]]
                               for row in rows], axis=0).tolist() if rows else [0.] * 8
                for name in ("pair_cosine", "nearest_margin", "pair_distance")}}
    return summary


def compare_groupings(adapter, prepared, count=40, *, shard_index=0, shards=1, completed=None, on_pair=None):
    """Audit the same seeded pairs and save per-pair evidence without embedding copies."""
    if not 1 <= shards <= count or not 0 <= shard_index < shards:
        raise ValueError("Invalid comparison shard")
    items = sorted(adapter.infer(prepared), key=lambda row: row["id"])
    if len(items) < count:
        raise ValueError("Not enough observed hosts for the requested comparison")
    vector_hash = hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    unit = np.array([row["v"] for row in items])
    norms = np.linalg.norm(unit, axis=1, keepdims=True)
    if not np.isfinite(unit).all() or not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid model vectors for grouping comparison")
    unit = np.stack([vector / np.linalg.norm(vector) for vector in unit])
    anchors = np.random.default_rng(0).choice(len(items), size=count, replace=False)
    plan = []
    for position, index in enumerate(anchors):
        if position % shards != shard_index:
            continue
        scores = np.array([unit[index] @ vector for vector in unit])
        ranking = sorted((i for i in range(len(items)) if i != index), key=lambda i: (-scores[i], items[i]["id"]))
        plan.append((position, index, ranking, scores))
    pairs = list(completed or [])
    allowed = {(position, items[index]["id"], items[ranking[0]]["id"]) for position, index, ranking, _ in plan}
    done = {(pair["index"], pair["a"], pair["b"]) for pair in pairs}
    if len(done) != len(pairs) or not done <= allowed or any(pair["embeddings_sha256"] != vector_hash for pair in pairs):
        raise ValueError("Saved comparison does not match the model or pair plan")

    def report():
        return {"schema": "grouping-comparison/2", "seed": 0, "model": dict(adapter.metadata),
                "requested_pairs": count, "shard_index": shard_index, "shards": shards,
                "complete": len(pairs) == len(plan), "embeddings_sha256": vector_hash,
                "pairs": sorted(pairs, key=lambda pair: pair["index"]), "summary": _summary(pairs),
                "note": "Descriptive comparison only; even attribution is not proof of explanation quality."}

    for position, index, ranking, scores in plan:
        first, second = items[index]["id"], items[ranking[0]]["id"]
        if (position, first, second) in done:
            continue
        pair = {"index": position, "a": first, "b": second, "embeddings_sha256": vector_hash, "groupings": {}}
        expected = {"pair_cosine": float(scores[ranking[0]]), "pair_distance": float(1 - scores[ranking[0]]),
                    "nearest_margin": float(scores[ranking[0]] - scores[ranking[1]])}
        outputs = []
        # Alternate order to distribute warmup effects across the comparison.
        for grouping in (("protocol", "service") if position % 2 == 0 else ("service", "protocol")):
            if on_pair:
                print(json.dumps({"pair": position, "grouping": grouping, "status": "started"}), flush=True)
            start = monotonic()
            result = explain_pair(adapter, prepared, first, second, grouping=grouping)
            seconds = monotonic() - start
            original_hash = result["sha256"]
            payload = {key: value for key, value in result.items() if key != "sha256"}
            if hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != original_hash:
                raise ValueError("Invalid explanation hash")
            if (sorted(result["embeddings"], key=lambda row: row["id"]) != items or result["model"] != adapter.metadata
                    or result["rank"] != 1 or result["runner"] != items[ranking[1]]["id"]
                    or [row["id"] for row in result["ranking"]] != [items[i]["id"] for i in ranking]):
                raise ValueError("Explanation changed embeddings or nearest-neighbor ranking")
            for name, output in result["outputs"].items():
                total = output["base_value"] + sum(row["value"] for row in output["contributions"])
                if (not np.isfinite([total, output["value"]]).all() or abs(total - output["value"]) > 1e-8
                        or abs(output["value"] - expected[name]) > 1e-8):
                    raise ValueError("Explanation output or additivity mismatch")
            outputs.append(result)
            pair["groupings"][grouping] = {"seconds": seconds, "model_calls": result["model_calls"],
                "active_groups": result["active_group_count"], "outputs": result["outputs"],
                "explanation_sha256": original_hash}
        if outputs[0]["background_hosts"] != outputs[1]["background_hosts"]:
            raise ValueError("Comparison changed the background")
        pair["background_hosts"] = outputs[0]["background_hosts"]
        pairs.append(pair)
        if on_pair:
            on_pair(report())
    return report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-code", type=Path)
    parser.add_argument("--processed", type=Path, default=Path("data/late_benchmark/processed"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grouping", choices=("service", "protocol"), default="service")
    parser.add_argument("--compare-groupings", action="store_true")
    parser.add_argument("--pairs", type=int, choices=range(30, 51), default=40)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--window", default="test_day90")
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.sample_size is not None and args.sample_size <= 0:
        parser.error("sample-size must be positive")
    adapter = Codebook(args.checkpoint, "multiday-codebook-v1", args.model_code)
    csv = args.csv.read_text() if args.csv else observation(adapter, args.processed, args.window, args.sample_size)
    prepared = adapter.preprocess(csv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    def publish(result):
        result["comparison_code_sha256"] = source_hash
        result = annotate(result, csv, args.window, args.sample_size, provided=args.csv is not None)
        temporary = args.out.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
        temporary.replace(args.out)
        if args.compare_groupings:
            print(json.dumps({"completed_pairs": len(result["pairs"]), "shard": args.shard_index,
                              "summary": {key: {k: v for k, v in stats.items() if k != "mean_absolute_contributions"}
                                          for key, stats in result["summary"].items()}}), flush=True)
    if args.compare_groupings:
        completed = None
        if args.resume and args.out.exists():
            previous = json.loads(args.out.read_text())
            previous_digest = previous.pop("sha256")
            valid_hash = hashlib.sha256(json.dumps(previous, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if (previous_digest != valid_hash or previous["requested_pairs"] != args.pairs
                    or previous["shards"] != args.shards or previous["shard_index"] != args.shard_index
                    or previous["input_sha256"] != csv_digest(csv) or previous["model"] != adapter.metadata
                    or previous["comparison_code_sha256"] != source_hash):
                raise ValueError("Resume input, model or comparison code changed")
            completed = previous["pairs"]
        result = compare_groupings(adapter, prepared, args.pairs, shard_index=args.shard_index, shards=args.shards,
                                   completed=completed, on_pair=publish)
    else:
        first, second = select_pair(adapter, prepared)
        result = explain_pair(adapter, prepared, first, second, grouping=args.grouping)
    publish(result)
