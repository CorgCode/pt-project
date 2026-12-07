"""Потоковая загрузка временных окон LANL NetFlow."""

from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path

import pandas as pd


from pipeline.lanl_netflow import (
    iter_raw_chunks,
    canonicalize,
)

RAW_DIR = Path(os.environ.get("PT_TRACE_RAW", "data/raw"))

CHUNK_SIZE = 500_000

CATEGORY_COLUMNS = (
    "src",
    "dst",
    "src_port",
    "dst_port",
    "proto",
)


def day_bounds(day, start_hour=10, end_hour=14):
    origin = (day - 1) * 86400

    start = origin + start_hour * 3600
    end = origin + end_hour * 3600

    return start, end


def find_day_file(day):
    path = RAW_DIR / f"netflow_day-{day:02d}"

    if path.exists():
        return path

    compressed = path.with_suffix(".bz2")

    if compressed.exists():
        return compressed

    raise FileNotFoundError(
        f"No raw data for Day {day:02d}"
    )


def load_window(day, start, end):
    path = find_day_file(day)

    parts = []
    bad = Counter()

    total_rows = 0
    selected_rows = 0

    started = time.perf_counter()

    for raw in iter_raw_chunks(
        path,
        chunksize=CHUNK_SIZE,
        strict=True,
    ):
        total_rows += len(raw)

        timestamps = pd.to_numeric(
            raw["Time"],
            errors="coerce",
        )

        mask = (
            (timestamps >= start)
            & (timestamps < end)
        )

        if not mask.any():
            continue

        flows, counts = canonicalize(
            raw.loc[mask]
        )

        bad.update(counts)

        # Исключаем потоки, пересекающие
        # правую границу окна.
        flows = flows.loc[
            flows["ts"] + flows["duration"] <= end
        ].copy()

        if flows.empty:
            continue

        selected_rows += len(flows)

        # Компактное представление строковых полей.
        for col in CATEGORY_COLUMNS:
            flows[col] = flows[col].astype("category")

        parts.append(flows)

    if not parts:
        raise ValueError(
            f"No flows in Day {day}: [{start}, {end})"
        )

    # Объединяем словари категорий перед concat.
    for col in CATEGORY_COLUMNS:
        categories = parts[0][col].cat.categories

        for part in parts[1:]:
            categories = categories.union(
                part[col].cat.categories
            )

        for part in parts:
            part[col] = part[col].cat.set_categories(
                categories
            )

    flows = pd.concat(
        parts,
        ignore_index=True,
    )

    del parts

    elapsed = time.perf_counter() - started

    print(
        f"Day {day:02d} | "
        f"window=[{start}, {end})",
        flush=True,
    )

    print(
        f"Scanned rows: {total_rows:,}",
        flush=True,
    )

    print(
        f"Selected rows: {selected_rows:,}",
        flush=True,
    )

    print(
        f"Invalid selected rows: {dict(bad)}",
        flush=True,
    )

    memory = flows.memory_usage(
        deep=True
    ).sum() / 1024**2

    print(
        f"DataFrame memory: {memory:.2f} MB",
        flush=True,
    )

    print(
        f"Loading time: {elapsed:.2f} sec",
        flush=True,
    )

    return flows