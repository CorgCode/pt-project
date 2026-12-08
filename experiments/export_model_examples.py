"""Compute resumable full-observation examples with the verified Codebook."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

from app.operator.explanations import validate_explanation
from deploy.inference.codebook import Codebook
from deploy.inference.pair_explanation import explain_pair
from deploy.inference.service import verified_artifacts
from experiments.model_explanations import annotate


def seal(result):
    result.pop("sha256", None)
    result["sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return result


def save(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--baseline-dir", type=Path)
    args = parser.parse_args()
    if not 1 <= args.shards <= 12 or not 0 <= args.shard_index < args.shards:
        parser.error("Invalid shard")
    artifacts = verified_artifacts(args.models, "multiday-codebook-v1", args.manifest_sha256)
    adapter = Codebook(artifacts["model.pkl"], "multiday-codebook-v1", artifacts["model_code.tar"])
    csv = args.csv.read_text()
    digest = hashlib.sha256(csv.encode()).hexdigest()
    plan = json.loads(args.plan.read_text())
    if digest != plan["input_sha256"]:
        raise ValueError("CSV differs from the selected full observation")
    prepared = adapter.preprocess(csv)
    if len(prepared[0]) != 10000 or len(prepared[1]) != 118 or set((prepared[0].ts // 86400 + 1).astype(int)) != {90}:
        raise ValueError("Examples require day 90, exactly 10000 records and 118 hosts")
    args.out.mkdir(parents=True, exist_ok=True)
    baseline = None
    if args.baseline_dir:
        original = json.loads((args.baseline_dir / "leader-day90-pair.json").read_text())
        sidecar = json.loads((args.baseline_dir / "leader-day90-service.json").read_text())
        if sidecar["base_sha256"] != original["sha256"]:
            raise ValueError("Baseline sidecar mismatch")
        baseline = {"protocol": original, "service": {**original, **sidecar["result"]}}
    started = monotonic()
    for index, pair in enumerate(plan["pairs"]):
        if (args.baseline_only and index != 0) or (not args.baseline_only and index % args.shards != args.shard_index):
            continue
        for grouping in ("protocol", "service"):
            path = args.out / f"{index + 1:02d}-{grouping}.json"
            ticket = {"a": pair["a"], "b": pair["b"], "digest": digest, "grouping": grouping}
            if path.exists():
                result = validate_explanation(json.loads(path.read_text()), ticket)
                if result["background_size"] != 5 or result.get("calculation", {}).get("input_records") != 10000:
                    raise ValueError("Saved result is not a complete five-background full observation")
                print(json.dumps({"pair": index + 1, "grouping": grouping, "status": "resumed"}), flush=True)
            else:
                print(json.dumps({"pair": index + 1, "grouping": grouping, "status": "started"}), flush=True)
                result = annotate(explain_pair(adapter, prepared, pair["a"], pair["b"], grouping=grouping), csv, provided=True)
                result["artifact_manifest_sha256"] = args.manifest_sha256
                result["example"] = {"index": index + 1, "clusters": pair["clusters"],
                                     "cluster_count": 3, "clustering": plan["clustering"],
                                     "selection_margin": pair["margin"]}
                seal(result)
                validate_explanation(result, ticket)
                if result["background_size"] != 5 or result["rank"] != 1:
                    raise ValueError("Expected the nearest neighbor and five backgrounds")
                save(path, result)
            if index == 0 and baseline:
                differences = []
                for name, output in result["outputs"].items():
                    old = baseline[grouping]["outputs"][name]
                    differences += [abs(output[key] - old[key]) for key in ("value", "base_value")]
                    differences += [abs(a["value"] - b["value"]) for a, b in zip(output["contributions"], old["contributions"], strict=True)]
                comparison = {"grouping": grouping, "maximum_absolute_difference": max(differences),
                              "before": baseline[grouping]["outputs"], "after": result["outputs"]}
                save(args.out / f"baseline-{grouping}.json", comparison)
                if max(differences) > 1e-5:
                    raise ValueError("Baseline differs by more than 1e-5; stop before other pairs")
            print(json.dumps({"pair": index + 1, "grouping": grouping, "status": "REAL",
                              "model_calls": result["model_calls"], "seconds": result["calculation"]["seconds"],
                              "elapsed": monotonic() - started, "sha256": result["sha256"]}), flush=True)


if __name__ == "__main__":
    main()
