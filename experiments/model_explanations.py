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


def observation(adapter, processed):
    processed = Path(processed)
    flows = pd.read_csv(processed / "flows/test_day90.csv", nrows=50000,
                        dtype={name: "string" for name in ("src", "dst", "proto", "src_port", "dst_port")})
    cohort = set(adapter.hosts)
    flows = flows[flows.src.isin(cohort) & flows.dst.isin(cohort)]
    counts = pd.concat([flows.src, flows.dst]).value_counts()
    population = set(counts.head(120).index)
    flows = flows[flows.src.isin(population) & flows.dst.isin(population)].head(10000)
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


def annotate(result, csv):
    result["input_sha256"] = csv_digest(csv)
    result["data_window"] = {"day": 90, "flows": len(pd.read_csv(io.StringIO(csv))),
                             "scope": "first 50000 records; source-cohort endpoints; top 120 observed hosts; at most 10000 retained flows; illustrative slice, not the full benchmark hour"}
    result.pop("sha256", None)
    result["sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return result


def compare_groupings(adapter, prepared, count=40):
    """Use the same seeded anchors, nearest neighbors and backgrounds for both schemes."""
    items = sorted(adapter.infer(prepared), key=lambda row: row["id"])
    if len(items) < count:
        raise ValueError("Not enough observed hosts for the requested comparison")
    unit = np.array([row["v"] for row in items])
    norms = np.linalg.norm(unit, axis=1, keepdims=True)
    if not np.isfinite(unit).all() or not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid model vectors for grouping comparison")
    unit /= norms
    anchors = np.random.default_rng(0).choice(len(items), size=count, replace=False)
    pairs, summary = [], {}
    for index in anchors:
        scores = unit @ unit[index]
        scores[index] = -np.inf
        neighbor = int(np.argmax(scores))
        first, second = items[index]["id"], items[neighbor]["id"]
        pair = {"a": first, "b": second}
        outputs = []
        for grouping in ("protocol", "service"):
            start = monotonic()
            result = explain_pair(adapter, prepared, first, second, grouping=grouping)
            outputs.append(result)
            stats = summary.setdefault(grouping, {"seconds": 0., "model_calls": 0, "active_groups": 0,
                                                  "mean_absolute_contributions": {}})
            stats["seconds"] += monotonic() - start
            stats["model_calls"] += result["model_calls"]
            stats["active_groups"] += result["active_group_count"] / count
            for name, output in result["outputs"].items():
                values = np.abs([row["value"] for row in output["contributions"]]) / count
                stats["mean_absolute_contributions"].setdefault(name, np.zeros(8))
                stats["mean_absolute_contributions"][name] += values
        if (outputs[0]["background_hosts"] != outputs[1]["background_hosts"] or
                abs(outputs[0]["outputs"]["pair_cosine"]["value"] - outputs[1]["outputs"]["pair_cosine"]["value"]) > 1e-8):
            raise ValueError("Comparison changed the background or model prediction")
        pair["background_hosts"] = outputs[0]["background_hosts"]
        pairs.append(pair)
    for grouping, stats in summary.items():
        stats["labels"] = group_labels(grouping)
        stats["mean_absolute_contributions"] = {key: values.tolist() for key, values in stats["mean_absolute_contributions"].items()}
    return {"schema": "grouping-comparison/1", "seed": 0, "model": dict(adapter.metadata),
            "pairs": pairs, "summary": summary,
            "note": "Descriptive comparison only; even attribution is not proof of explanation quality."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-code", type=Path)
    parser.add_argument("--processed", type=Path, default=Path("data/late_benchmark/processed"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grouping", choices=("service", "protocol"), default="service")
    parser.add_argument("--compare-groupings", action="store_true")
    parser.add_argument("--pairs", type=int, choices=range(30, 51), default=40)
    args = parser.parse_args()
    adapter = Codebook(args.checkpoint, "multiday-codebook-v1", args.model_code)
    csv = observation(adapter, args.processed)
    prepared = adapter.preprocess(csv)
    if args.compare_groupings:
        result = annotate(compare_groupings(adapter, prepared, args.pairs), csv)
    else:
        first, second = select_pair(adapter, prepared)
        result = annotate(explain_pair(adapter, prepared, first, second, grouping=args.grouping), csv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    if args.compare_groupings:
        print(json.dumps({"pairs": len(result["pairs"]), "summary": result["summary"]}))
        raise SystemExit(0)
    print(json.dumps({"a": first, "b": second, "cosine": result["outputs"]["pair_cosine"]["value"],
                      "margin": result["outputs"]["nearest_margin"]["value"], "model_calls": result["model_calls"]}))
