"""Подготовка многодневных признаков TRACE и TGF."""

from __future__ import annotations

import os

os.environ["PT_COMPACT"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["OMP_NUM_THREADS"] = "6"

import argparse
import time
from pathlib import Path

import numpy as np


from pipeline.data import ProcessedData

from .trace import extract_features

from .static import (
    graph_features,
)

from evaluation.knn_consistency import (
    build_reference_features,
)

from .netflow import (
    load_window,
    day_bounds,
)

OUTPUT = Path(os.environ.get("PT_TRACE_WORK", "runs/trace_persistent_contacts")) / "features"

SOURCE = Path(os.environ.get("PT_TRACE_PROCESSED", "runs/lanl_day02/processed"))

WINDOW_SIZE = 3600
MIN_EVENTS = 20

EXCLUDED = ("hourly",)


def normalize(x):
    return x / np.maximum(
        np.linalg.norm(
            x, axis=1, keepdims=True
        ),
        1e-8,
    )


def active_hosts(flows, hosts):
    counts = (
        flows["src"].value_counts()
        .add(
            flows["dst"].value_counts(),
            fill_value=0,
        )
    )

    return (
        counts.reindex(hosts)
        .fillna(0)
        .to_numpy() >= MIN_EVENTS
    )


def prepare_day(day, hosts, fitted, start_hour, end_hour):
    started = time.perf_counter()

    output = OUTPUT / (
        f"day{day:02d}_{start_hour:02d}_{end_hour:02d}_1h.npz"
    )

    start, end = day_bounds(
        day, start_hour, end_hour
    )

    edges = np.arange(
        start,
        end + WINDOW_SIZE,
        WINDOW_SIZE,
    )

    if output.exists():
        with np.load(output) as cache:
            assert np.array_equal(
                cache["hosts"], hosts
            )
            assert np.array_equal(
                cache["edges"], edges
            )

            for key in (
                "features", "static",
                "behavior", "active",
            ):
                assert cache[key].shape[:2] == (
                    len(edges) - 1, len(hosts)
                )
                assert np.isfinite(cache[key]).all()

        print(
            f"Day {day:02d}: cache exists, skipping",
            flush=True,
        )

        return

    print(
        f"\nPreparing Day {day:02d}",
        flush=True,
    )

    flows = load_window(day, start, end)

    trace_all = []
    graph_all = []
    behavior_all = []
    active_all = []

    for i in range(len(edges) - 1):
        window_start = int(edges[i])
        window_end = int(edges[i + 1])

        window_started = time.perf_counter()

        mask = (
            (flows["ts"] >= window_start)
            & (flows["ts"] < window_end)
        )

        part = flows.loc[mask].copy()

        if part.empty:
            raise ValueError(
                f"Empty window: Day {day}, {i}"
            )

        active = active_hosts(part, hosts)

        trace = extract_features(
            part,
            hosts,
            window_start,
            window_end,
        )

        static = graph_features(
            part,
            hosts,
        )

        profile = build_reference_features(
            part,
            hosts=hosts,
            fitted=fitted,
            exclude_blocks=EXCLUDED,
        )

        behavior = normalize(
            profile.to_numpy(dtype=np.float32)
        )

        trace = np.asarray(
            trace, dtype=np.float32
        )

        static = np.asarray(
            static, dtype=np.float32
        )

        assert trace.shape == (len(hosts), 382)
        assert static.shape == (len(hosts), 512)

        assert np.isfinite(trace).all()
        assert np.isfinite(static).all()
        assert np.isfinite(behavior).all()

        trace_all.append(trace)
        graph_all.append(static)
        behavior_all.append(behavior)
        active_all.append(active)

        elapsed = (
            time.perf_counter() - window_started
        )

        print(
            f"Window {i + 1:02d}/{len(edges) - 1} | "
            f"flows={len(part):,} | "
            f"active={active.sum()} | "
            f"{elapsed:.2f} sec",
            flush=True,
        )

        del part, mask, profile

    del flows

    # Сначала записываем временный файл.
    # При прерывании готовый кэш не повреждается.
    temporary = output.with_suffix(".tmp.npz")

    np.savez_compressed(
        temporary,
        features=np.stack(trace_all),
        static=np.stack(graph_all),
        behavior=np.stack(behavior_all),
        active=np.stack(active_all),
        hosts=np.asarray(hosts, dtype=str),
        edges=edges,
        day=np.asarray(day),
    )

    temporary.replace(output)

    print("Saved:", output, flush=True)

    print(
        f"Day {day:02d} completed in "
        f"{time.perf_counter() - started:.2f} sec",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--first-day", type=int, default=2
    )

    parser.add_argument(
        "--last-day", type=int, default=12
    )

    parser.add_argument(
        "--start-hour", type=int, default=10
    )

    parser.add_argument(
        "--end-hour", type=int, default=14
    )

    args = parser.parse_args()

    if not (
        2 <= args.first_day <= args.last_day <= 12
    ):
        raise ValueError(
            "Training days must be within Days02–12"
        )

    if not (
        0 <= args.start_hour < args.end_hour <= 24
    ):
        raise ValueError("Invalid hour range")

    OUTPUT.mkdir(
        parents=True, exist_ok=True
    )

    data = ProcessedData(SOURCE)

    hosts = list(map(str, data.cohort))

    assert len(hosts) == 6453

    print("Cohort:", len(hosts), flush=True)

    print(
        "Fitting behavioral reference on Day02",
        flush=True,
    )

    source_flows = data.training_flows()

    _, fitted = build_reference_features(
        source_flows,
        hosts=hosts,
        return_fitted=True,
        exclude_blocks=EXCLUDED,
    )

    del source_flows, data

    started = time.perf_counter()

    for day in range(
        args.first_day, args.last_day + 1
    ):
        prepare_day(
            day,
            hosts,
            fitted,
            args.start_hour,
            args.end_hour,
        )

    print(
        "\nTotal preparation time:",
        round(time.perf_counter() - started, 2),
        "seconds",
        flush=True,
    )


if __name__ == "__main__":
    main()