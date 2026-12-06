"""Compare spherical k-means on three bounded LANL 2017 flow samples."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from evaluation.clusters import compare, observed_services, partition
from evaluation.knn_consistency import build_reference_features
from pipeline.lanl_netflow import read_canonical


def prefix(path: Path, limit: int) -> tuple[pd.DataFrame, dict]:
    rejected = Counter()
    with closing(read_canonical(path, chunksize=limit, bad=rejected)) as chunks:
        flows = next(chunks)
    if flows.empty:
        raise ValueError(f"{path}: no valid NetFlow records")
    return flows, {
        "valid_rows": len(flows), "rejected_rows": sum(rejected.values()),
        "first_timestamp": int(flows.ts.min()), "last_timestamp": int(flows.ts.max()),
    }


def audit(early: Path, later: Path, reference: Path, rows: int) -> dict:
    first_flows, first_info = prefix(early, rows)
    later_flows, later_info = prefix(later, rows)
    ref_flows, ref_info = prefix(reference, rows)
    with TemporaryDirectory() as tmp:
        reference_csv = Path(tmp) / "services.csv"
        ref_flows[["dst", "proto", "dst_port"]].to_csv(reference_csv, index=False)
        references = {n: observed_services(reference_csv, n) for n in (1, 3)}

    results = []
    for method, excluded in (("behavioral", ()), ("behavioral_without_ports", ("ports",))):
        first, fitted = build_reference_features(
            first_flows, return_fitted=True, exclude_blocks=excluded,
        )
        second = build_reference_features(later_flows, fitted=fitted, exclude_blocks=excluded)
        for count in (3, 6):
            results.append(metrics(method, first, second, references, count))
            if method == "behavioral":
                rng = np.random.default_rng(42)
                random_first = pd.DataFrame(rng.standard_normal(first.shape), index=first.index)
                random_later = pd.DataFrame(rng.standard_normal(second.shape), index=second.index)
                results.append(metrics("random", random_first, random_later, references, count))
    return {
        "row_limit_per_window": rows,
        "windows": {"first": first_info, "later": later_info, "service_reference": ref_info},
        "results": results,
    }


def metrics(method, first, second, references, count) -> dict:
    labels, later = partition(first, count), partition(second, count)
    return {
        "method": method, "groups": count, "dimensions": first.shape[1],
        "group_sizes": sorted(labels.value_counts().tolist(), reverse=True),
        "temporal": compare(labels, later),
        "services": {n: compare(labels, ref) for n, ref in references.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early", required=True, type=Path)
    parser.add_argument("--later", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=250_000)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    if len({path.resolve() for path in (args.early, args.later, args.reference)}) != 3:
        parser.error("provide separate files for each of the three windows")
    try:
        report = audit(args.early, args.later, args.reference, args.rows)
    except (OSError, ValueError, StopIteration) as error:
        parser.error(str(error) or "an input has no NetFlow records")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
