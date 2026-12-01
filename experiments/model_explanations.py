"""Reproduce the real day-90 pair explanation without training or score tuning."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deploy.inference.adapter import csv_digest
from deploy.inference.codebook import Codebook
from deploy.inference.pair_explanation import explain_pair, traffic_summary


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-code", type=Path)
    parser.add_argument("--processed", type=Path, default=Path("data/late_benchmark/processed"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    adapter = Codebook(args.checkpoint, "multiday-codebook-v1", args.model_code)
    csv = observation(adapter, args.processed)
    prepared = adapter.preprocess(csv)
    first, second = select_pair(adapter, prepared)
    result = annotate(explain_pair(adapter, prepared, first, second), csv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"a": first, "b": second, "cosine": result["outputs"]["pair_cosine"]["value"],
                      "margin": result["outputs"]["nearest_margin"]["value"], "model_calls": result["model_calls"]}))
