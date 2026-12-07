"""Общие мелочи: константы, чтение CSV с векторами, проверки входных данных.

Режимы близости: cosine (косинус угла, больше — ближе, длина вектора не важна) и euclidean (расстояние, меньше — ближе).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_K = 10
METRICS = ("cosine", "euclidean")
BASE_COLUMNS = ["query_host", "query_kind", "rank", "neighbor_host"]


def embeddings_file(space_dir: Path, window: str = "train") -> Path:
    """train -> embeddings.csv, остальные окна -> <окно>.csv."""
    return Path(space_dir) / ("embeddings.csv" if window == "train" else f"{window}.csv")


def score_column(metric: str) -> str:
    return "cosine" if metric == "cosine" else "distance"


def _check_ids(ids: pd.Index, what: str) -> None:
    if ids.has_duplicates:
        raise ValueError(f"{what}: повторяющиеся host_id")
    if ids.isna().any():
        raise ValueError(f"{what}: пустые host_id")


def _matrix(frame: pd.DataFrame, what: str) -> np.ndarray:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{what}: нужна непустая таблица")
    try:
        x = frame.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what}: эмбеддинги должны содержать только числа") from exc
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError(f"{what}: эмбеддинги должны быть конечной непустой матрицей")
    return x


def read_vectors(path: str | Path) -> pd.DataFrame:
    """CSV: первая колонка — host_id, остальные — числа (формат embeddings.csv)."""
    df = pd.read_csv(path, dtype={0: str})
    df = df.set_index(df.columns[0])
    df.index = df.index.astype(str)
    df.index.name = "host_id"
    return df
