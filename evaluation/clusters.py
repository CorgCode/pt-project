"""Exploratory comparison of host clusters with observed services and another window."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from evaluation.io import load_embeddings
from hostquery.groups import fit_unit


def partition(embeddings: pd.DataFrame, count: int) -> pd.Series:
    embeddings = embeddings.sort_index()
    if embeddings.empty:
        raise ValueError("embeddings must contain at least one host")
    rows = embeddings.to_numpy(dtype=float)
    scale = np.abs(rows).max(axis=1)
    if np.any(scale == 0):
        host = embeddings.index[np.flatnonzero(scale == 0)[0]]
        raise ValueError(f"{host!r}: zero embedding")
    rows = rows / scale[:, None]
    unit = rows / np.linalg.norm(rows, axis=1)[:, None]
    return pd.Series(fit_unit(unit, count)["labels"], index=embeddings.index)


def observed_services(path: Path, top_services: int) -> pd.Series:
    """Group destination hosts by their most frequently observed services."""
    columns = ["dst", "proto", "dst_port"]
    flows = pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)
    for column in columns:
        flows[column] = flows[column].str.strip()
    flows["proto"] = flows["proto"].str.upper()
    flows = flows.loc[flows[columns].ne("").all(axis=1)]
    counts = flows.value_counts(columns).rename("records").reset_index()
    counts = counts.sort_values(["dst", "records", "proto", "dst_port"],
                                ascending=[True, False, True, True])
    top = counts.groupby("dst", sort=False).head(top_services)
    hosts, labels, codebook = [], [], {}
    for host, rows in top.groupby("dst", sort=False):
        signature = tuple(sorted(zip(rows["proto"], rows["dst_port"])))
        hosts.append(host)
        labels.append(codebook.setdefault(signature, len(codebook)))
    return pd.Series(labels, index=hosts, dtype=int)


def compare(first: pd.Series, second: pd.Series) -> dict:
    shared = first.index.intersection(second.index)
    a, b = first.loc[shared], second.loc[shared]
    count = len(shared)
    groups_a, groups_b = a.nunique(), b.nunique()
    # All-in-one and all-singleton partitions carry no usable grouping evidence.
    measurable = 1 < groups_a < count and 1 < groups_b < count
    return {
        "adjusted_rand": float(adjusted_rand_score(a, b)) if measurable else None,
        "shared_hosts": count,
        "first_hosts": len(first),
        "second_hosts": len(second),
        "first_groups_on_shared_hosts": int(groups_a),
        "second_groups_on_shared_hosts": int(groups_b),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--reference-flows", type=Path, required=True, help="independent flow window")
    parser.add_argument("--later-embeddings", type=Path)
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--top-services", type=int, default=1,
                        help="size of each destination host's reference service set")
    args = parser.parse_args()
    if args.groups < 2:
        parser.error("--groups must be at least 2")
    if args.top_services < 1:
        parser.error("--top-services must be positive")
    try:
        labels = partition(load_embeddings(args.embeddings), args.groups)
        external = observed_services(args.reference_flows, args.top_services)
        report = {
            "method": "spherical-k-means",
            "requested_groups": args.groups,
            "reference_top_services": args.top_services,
            "group_sizes": sorted(labels.value_counts().tolist(), reverse=True),
            "observed_service_agreement": compare(labels, external),
        }
        if args.later_embeddings is not None:
            later = partition(load_embeddings(args.later_embeddings), args.groups)
            report["temporal_agreement"] = compare(labels, later)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
