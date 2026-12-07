"""Точный поиск ближайших соседей хостов в эмбеддинг-пространстве.

Два режима близости:
  cosine     — косинус угла между векторами (длина вектора не важна); больше — ближе. Векторы приводятся к единичной длине.
  euclidean  — евклидово расстояние между исходными векторами (длина важна); меньше — ближе.
Поиск полный (без приближений): для тысяч хостов он занимает миллисекунды.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_K = 10
METRICS = ("cosine", "euclidean")
CHUNK = 256                       # запросов за один проход: ограничивает память матрицы близостей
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


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1.0, n)               # нулевой вектор остаётся нулевым


def read_vectors(path: str | Path) -> pd.DataFrame:
    """CSV: первая колонка — host_id, остальные — числа (формат embeddings.csv)."""
    df = pd.read_csv(path, dtype={0: str})
    df = df.set_index(df.columns[0])
    df.index = df.index.astype(str)
    df.index.name = "host_id"
    return df


class NeighborIndex:
    """Индекс эмбеддингов: ``query_host`` — для хоста из индекса, ``query_vector`` — для нового вектора."""

    def __init__(self, emb: pd.DataFrame, metric: str = "cosine"):
        if metric not in METRICS:
            raise ValueError(f"metric должен быть одним из {METRICS}")
        x = _matrix(emb, "индекс")
        ids = pd.Index(emb.index.astype(str))
        _check_ids(ids, "индекс")
        self.metric = metric
        self.hosts = ids
        self.dim = x.shape[1]
        self._raw = x
        self._norm = np.linalg.norm(x, axis=1)
        self._zero = self._norm == 0
        self._data = _unit(x) if metric == "cosine" else x
        self._sq = (x * x).sum(1)
        self._pos = {h: i for i, h in enumerate(ids)}

    @classmethod
    def from_csv(cls, path: str | Path, metric: str = "cosine") -> "NeighborIndex":
        return cls(read_vectors(path), metric)

    def __len__(self) -> int:
        return len(self.hosts)

    def __contains__(self, host_id) -> bool:
        return str(host_id) in self._pos

    # ---- запросы -------------------------------------------------------------------------------------
    def query_host(self, host_id, k: int = DEFAULT_K, threshold: float | None = None) -> pd.DataFrame:
        return self.query_hosts([host_id], k, threshold)

    def query_hosts(self, host_ids, k: int = DEFAULT_K, threshold: float | None = None) -> pd.DataFrame:
        """Соседи хостов из индекса; сам хост в выдачу не попадает."""
        ids = [str(h) for h in host_ids]
        missing = [h for h in ids if h not in self._pos]
        if missing:
            raise KeyError(f"хостов нет в индексе: {', '.join(missing[:5])}" + (" ..." if len(missing) > 5 else ""))
        rows = np.array([self._pos[h] for h in ids])
        if self.metric == "cosine":
            zero = [h for h, r in zip(ids, rows) if self._zero[r]]
            if zero:
                raise ValueError(f"нулевой вектор у хоста {zero[0]}: косинус не определён")
        return self._search(ids, self._raw[rows], "existing", k, threshold, self_rows=rows)

    def query_vector(self, vector, k: int = DEFAULT_K, threshold: float | None = None,
                     query_id: str = "new") -> pd.DataFrame:
        return self.query_vectors(pd.DataFrame([np.asarray(vector, dtype=float)], index=[query_id]), k, threshold)

    def query_vectors(self, vectors: pd.DataFrame, k: int = DEFAULT_K, threshold: float | None = None) -> pd.DataFrame:
        """Соседи для векторов извне индекса (новые хосты, другое окно). Сам вектор из индекса не исключается."""
        q = _matrix(vectors, "запрос")
        ids = pd.Index(vectors.index.astype(str))
        _check_ids(ids, "запрос")
        if q.shape[1] != self.dim:
            raise ValueError(f"размерность запроса {q.shape[1]} не совпадает с индексом {self.dim}")
        if self.metric == "cosine":
            zero = np.linalg.norm(q, axis=1) == 0
            if zero.any():
                raise ValueError(f"нулевой вектор у запроса {ids[int(np.argmax(zero))]}: косинус не определён")
        return self._search(list(ids), q, "new", k, threshold, self_rows=None)

    def query_all(self, k: int = DEFAULT_K, threshold: float | None = None) -> pd.DataFrame:
        """Соседи всех хостов индекса (в режиме cosine — кроме хостов с нулевым вектором)."""
        ok = [h for h, z in zip(self.hosts, self._zero) if not (z and self.metric == "cosine")]
        return self.query_hosts(ok, k, threshold)

    # ---- ядро ----------------------------------------------------------------------------------------
    def _scores(self, q: np.ndarray) -> np.ndarray:
        """Матрица «запрос × индекс»: косинус (больше — ближе) или расстояние (меньше — ближе)."""
        if self.metric == "cosine":
            return _unit(q) @ self._data.T
        d2 = (q * q).sum(1)[:, None] + self._sq[None, :] - 2.0 * (q @ self._data.T)
        return np.sqrt(np.maximum(d2, 0.0))

    def _search(self, ids, q, kind, k, threshold, self_rows) -> pd.DataFrame:
        if int(k) != k or k < 1:
            raise ValueError("k должно быть целым числом >= 1")
        k = int(k)
        cos = self.metric == "cosine"
        col = score_column(self.metric)
        columns = [*BASE_COLUMNS, col]
        parts = []
        for start in range(0, len(ids), CHUNK):
            s = self._scores(q[start:start + CHUNK])
            if self_rows is not None:
                s[np.arange(len(s)), self_rows[start:start + CHUNK]] = -np.inf if cos else np.inf
            order = np.argsort(-s if cos else s, axis=1, kind="stable")[:, :k]      # при равенстве — порядок хостов в индексе
            top = np.take_along_axis(s, order, axis=1)
            for r in range(len(order)):
                keep = np.isfinite(top[r])
                if threshold is not None:
                    keep &= (top[r] >= threshold) if cos else (top[r] <= threshold)
                n = int(keep.sum())
                parts.append(pd.DataFrame({
                    "query_host": ids[start + r], "query_kind": kind, "rank": np.arange(1, n + 1),
                    "neighbor_host": self.hosts[order[r][keep]], col: top[r][keep].astype(float)}))
        if not parts:
            return pd.DataFrame(columns=columns)
        return pd.concat(parts, ignore_index=True)[columns]
