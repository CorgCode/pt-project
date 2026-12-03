"""Prepare frozen references for multiday TRACE."""

from __future__ import annotations

import os

os.environ["PT_COMPACT"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["OMP_NUM_THREADS"] = "6"

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd


from pipeline.data import ProcessedData

from evaluation.temporal_reference import (
    generate_reference,
)

from evaluation.future_links import build_edges
from evaluation.partners import build_partners

from evaluation.structural_pairs import (
    build_judgments,
)

from .netflow import (
    load_window,
)

SOURCE = Path(os.environ.get("PT_TRACE_PROCESSED", "runs/lanl_day02/processed"))

OUTPUT = Path(os.environ.get("PT_TRACE_WORK", "runs/trace_persistent_contacts")) / "reference"

SEED = 0
MIN_EVENTS = 300
PAIRS_PER_ANCHOR = 10

REQUIRED_FILES = (
    "features.csv",
    "neighbors.csv",
    "edges.csv",
    "partners.csv",
    "pairs.csv",
    "triplets.csv",
    "eval_hosts.csv",
    "manifest.json",
)


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def prepare_flows(flows):
    flows = flows.copy()

    categories = (
        flows["src"].cat.categories.union(
            flows["dst"].cat.categories
        )
    )

    for col in ("src", "dst"):
        flows[col] = (
            flows[col]
            .cat.set_categories(categories)
        )

    flows["ts"] = pd.to_datetime(
        flows["ts"],
        unit="s",
    )

    return flows


def active_hosts(flows, hosts):
    nonself = flows.loc[
        flows["src"] != flows["dst"]
    ]

    counts = (
        nonself["src"].value_counts()
        .add(
            nonself["dst"].value_counts(),
            fill_value=0,
        )
    )

    counts = counts.reindex(hosts).fillna(0)

    return counts.index[
        counts >= MIN_EVENTS
    ].tolist()


def build_day_reference(
    day,
    start_seconds,
    train,
    cohort,
    source_manifest,
):
    started = time.perf_counter()

    start = (
        (day - 1) * 86400
        + start_seconds
    )

    end = start + 3600

    output = OUTPUT / f"day{day:02d}"

    manifest_path = output / "manifest.json"

    if all(
        (output / name).exists()
        for name in REQUIRED_FILES
    ):
        manifest = json.loads(
            manifest_path.read_text()
        )

        same_config = (
            manifest.get("target_day") == day
            and manifest.get("target_start") == start
            and manifest.get("target_end") == end
            and manifest.get("min_events") == MIN_EVENTS
            and manifest.get("seed") == SEED
            and manifest.get("pairs_per_anchor")
            == PAIRS_PER_ANCHOR
            and manifest.get("cohort_sha256")
            == source_manifest["cohort"]["sha256"]
        )

        if same_config:
            hashes = manifest.get(
                "files_sha256", {}
            )

            valid = all(
                name in hashes
                and sha256(output / name)
                == hashes[name]
                for name in REQUIRED_FILES
                if name != "manifest.json"
            )

            if valid:
                print(
                    "Reference already exists:",
                    output,
                    flush=True,
                )

                return

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    if manifest_path.exists():
        manifest_path.unlink()

    print(
        f"\nPreparing reference Day {day:02d}",
        flush=True,
    )

    flows = load_window(day, start, end)

    flows = prepare_flows(flows)

    hosts = active_hosts(flows, cohort)

    if len(hosts) < 25:
        raise RuntimeError(
            "Too few evaluable hosts"
        )

    print(
        "Cohort:",
        len(cohort),
        flush=True,
    )

    print(
        "Evaluable hosts:",
        len(hosts),
        flush=True,
    )

    pd.DataFrame(
        {"host_id": hosts}
    ).to_csv(
        output / "eval_hosts.csv",
        index=False,
    )

    print(
        "Building behavioral reference...",
        flush=True,
    )

    manifest = generate_reference(
        train,
        flows,
        hosts,
        output,
        ks=(5, 10, 20),
        split="test",
    )

    print(
        "Building future links...",
        flush=True,
    )

    edges = build_edges(
        train,
        flows,
        hosts,
        seed=SEED,
        split="test",
        negatives_per_positive=1,
    )

    edges.to_csv(
        output / "edges.csv",
        index=False,
    )

    del edges

    print(
        "Building partner reference...",
        flush=True,
    )

    partners = build_partners(
        train,
        flows,
        hosts,
    )

    partners.to_csv(
        output / "partners.csv",
        index=False,
    )

    del partners

    print(
        "Building structural judgments...",
        flush=True,
    )

    pairs, triplets, judge = build_judgments(
        flows,
        hosts,
        tau_pos=None,
        seed=SEED,
        pairs_per_anchor=PAIRS_PER_ANCHOR,
    )

    pairs.to_csv(
        output / "pairs.csv",
        index=False,
    )

    triplets.to_csv(
        output / "triplets.csv",
        index=False,
    )

    del pairs, triplets, flows

    manifest.update(
        {
            "data_kind": source_manifest.get(
                "data_kind"
            ),
            "synthetic": False,
            "provenance_verified": False,
            "cohort_policy": "train_only",
            "cohort_sha256": source_manifest[
                "cohort"
            ]["sha256"],
            "n_cohort": len(cohort),
            "n_evaluable": len(hosts),
            "coverage": len(hosts) / len(cohort),
            "source_window": "train",
            "target_window": f"day{day:02d}",
            "target_day": day,
            "target_start": start,
            "target_end": end,
            "min_events": MIN_EVENTS,
            "seed": SEED,
            "pairs_per_anchor": PAIRS_PER_ANCHOR,
            "judgments": judge,
            "files_sha256": {
                name: sha256(output / name)
                for name in REQUIRED_FILES
                if name != "manifest.json"
            },
        }
    )

    temporary = output / "manifest.tmp.json"

    temporary.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(manifest_path)

    elapsed = time.perf_counter() - started

    print(
        f"Day {day:02d} reference completed "
        f"in {elapsed:.2f} sec",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--days",
        nargs="+",
        type=int,
        choices=[13],
        required=True,
    )

    parser.add_argument(
        "--target-start",
        type=int,
        default=45000,
    )

    args = parser.parse_args()

    if not 0 <= args.target_start <= 82800:
        parser.error("Invalid target start")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = ProcessedData(SOURCE)

    cohort = list(map(str, data.cohort))

    assert len(cohort) == 6453

    print(
        "Loading Day02 source...",
        flush=True,
    )

    train = prepare_flows(
        data.training_flows()
    )

    for day in args.days:
        build_day_reference(
            day,
            args.target_start,
            train,
            cohort,
            data.manifest,
        )

    print(
        "\nAll requested references completed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
