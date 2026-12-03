
"""TRACE — Temporal Representation through Activity and Context Encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "trace_embedding"
AUTHOR = "ElliOrNora"
DIM = 256
SHARED_COORDINATES = True

SEED = 42

FLOW_FEATURES = (
    "bytes",
    "packets",
    "resp_bytes",
    "resp_packets",
    "duration",
)

# Границы интервалов в логарифмическом пространстве.
HIST_EDGES = np.linspace(0.0, 24.0, 25)
N_BINS = len(HIST_EDGES) - 1

def host_positions(
    column: pd.Series,
    hosts: pd.Index,
) -> np.ndarray:
    """Преобразование идентификаторов хостов в номера строк."""

    if isinstance(column.dtype, pd.CategoricalDtype):
        mapping = hosts.get_indexer(
            column.cat.categories.astype(str)
        )

        codes = column.cat.codes.to_numpy()
        result = np.full(len(codes), -1, dtype=np.int64)

        valid = codes >= 0
        result[valid] = mapping[codes[valid]]

        return result

    return hosts.get_indexer(column.astype(str))

def distribution_features(
    flows: pd.DataFrame,
    hosts: list[str],
) -> np.ndarray:
    """Распределения характеристик потоков каждого хоста."""

    index = pd.Index(hosts)
    n_hosts = len(hosts)
    blocks = []

    # Входящие и исходящие потоки рассматриваются отдельно.
    for direction in ("src", "dst"):
        positions = host_positions(flows[direction], index)

        valid = positions >= 0
        rows = positions[valid]

        counts = np.bincount(
            rows,
            minlength=n_hosts,
        )

        blocks.append(
            np.log1p(counts).reshape(-1, 1)
        )

        for feature in FLOW_FEATURES:
            values = flows[feature].to_numpy(
                dtype=np.float64
            )[valid]

            values = np.nan_to_num(
                values,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            values = np.log1p(
                np.maximum(values, 0.0)
            )

            bins = np.searchsorted(
                HIST_EDGES,
                values,
                side="right",
            ) - 1

            bins = np.clip(bins, 0, N_BINS - 1)

            # Отдельная гистограмма для каждого хоста.
            histogram = np.bincount(
                rows * N_BINS + bins,
                minlength=n_hosts * N_BINS,
            ).reshape(n_hosts, N_BINS)

            histogram = histogram.astype(np.float32)

            # Преобразование частот в вероятности.
            histogram /= np.maximum(
                histogram.sum(axis=1, keepdims=True),
                1.0,
            )

            # Представление Хеллингера.
            histogram = np.sqrt(histogram)

            blocks.append(histogram)

    return np.concatenate(
        blocks,
        axis=1,
    ).astype(np.float32)

TIME_BINS = 60
FFT_BINS = 15
ACF_LAGS = (1, 2, 3, 5, 10, 15)

def rhythm_features(
    flows: pd.DataFrame,
    hosts: list[str],
    start: float,
    end: float,
) -> np.ndarray:
    """Временные и спектральные характеристики хостов."""

    if end <= start:
        raise ValueError("Invalid time window")

    index = pd.Index(hosts)
    n_hosts = len(hosts)
    blocks = []

    timestamps = flows["ts"].to_numpy(dtype=np.float64)

    time_valid = (
        (timestamps >= start)
        & (timestamps < end)
    )

    for direction in ("src", "dst"):
        positions = host_positions(
            flows[direction], index
        )

        valid = (positions >= 0) & time_valid

        rows = positions[valid]

        bins = (
            (timestamps[valid] - start)
            / (end - start)
            * TIME_BINS
        ).astype(np.int64)

        bins = np.clip(bins, 0, TIME_BINS - 1)

        flat_index = rows * TIME_BINS + bins

        # Количество потоков в каждом интервале.
        counts = np.bincount(
            flat_index,
            minlength=n_hosts * TIME_BINS,
        ).reshape(n_hosts, TIME_BINS)

        # Объём данных в каждом интервале.
        volumes = np.bincount(
            flat_index,
            weights=flows["bytes"].to_numpy(
                dtype=np.float64
            )[valid],
            minlength=n_hosts * TIME_BINS,
        ).reshape(n_hosts, TIME_BINS)

        for series in (counts, volumes):
            series = np.log1p(
                np.maximum(series, 0.0)
            )

            mean = series.mean(axis=1, keepdims=True)
            std = series.std(axis=1, keepdims=True)

            centered = series - mean

            # Статистики активности.
            blocks.extend([
                mean,
                std,
                series.max(axis=1, keepdims=True),
                (series > 0).mean(axis=1, keepdims=True),
            ])

            # Частотный спектр без постоянной составляющей.
            spectrum = np.abs(
                np.fft.rfft(centered, axis=1)
            )[:, 1:FFT_BINS + 1]

            spectrum /= np.maximum(
                spectrum.sum(axis=1, keepdims=True),
                1e-8,
            )

            blocks.append(spectrum)

            # Нормированная автокорреляция.
            energy = np.maximum(
                np.sum(centered ** 2, axis=1),
                1e-8,
            )

            correlations = []

            for lag in ACF_LAGS:
                corr = np.sum(
                    centered[:, :-lag]
                    * centered[:, lag:],
                    axis=1,
                ) / energy

                correlations.append(corr)

            blocks.append(
                np.column_stack(correlations)
            )

    return np.concatenate(
        blocks,
        axis=1,
    ).astype(np.float32)

CONTEXT_QUANTILES = (0.25, 0.5, 0.75, 0.9)

def interaction_statistics(
    counts: pd.Series,
    hosts: pd.Index,
) -> np.ndarray:
    """Статистики распределения взаимодействий."""

    result = np.zeros(
        (len(hosts), 10),
        dtype=np.float32,
    )

    for host, group in counts.groupby(
        level=0,
        observed=True,
        sort=False,
    ):
        row = hosts.get_indexer([str(host)])[0]

        if row < 0:
            continue

        values = group.to_numpy(dtype=np.float64)
        total = values.sum()

        if total <= 0:
            continue

        probabilities = values / total
        entropy = -np.sum(
            probabilities * np.log(probabilities)
        )

        normalized_entropy = (
            entropy / np.log(len(values))
            if len(values) > 1
            else 0.0
        )

        result[row] = [
            np.log1p(len(values)),
            np.log1p(total),
            normalized_entropy,
            probabilities.max(),
            np.sum(probabilities ** 2),
            np.mean(values == 1),
            *np.quantile(
                np.log1p(values),
                CONTEXT_QUANTILES,
            ),
        ]

    return result

def context_features(
    flows: pd.DataFrame,
    hosts: list[str],
) -> np.ndarray:
    """Структура сетевого окружения каждого хоста."""

    index = pd.Index(hosts)
    blocks = []

    for endpoint, peer in (
        ("src", "dst"),
        ("dst", "src"),
    ):
        selected = flows.loc[
            flows[endpoint].isin(index)
        ]

        # Распределение взаимодействий с партнёрами.
        peer_counts = selected.groupby(
            [endpoint, peer],
            observed=True,
            sort=False,
        ).size()

        blocks.append(
            interaction_statistics(
                peer_counts,
                index,
            )
        )

        # Распределение используемых сервисов.
        service_counts = selected.groupby(
            [endpoint, "proto", "dst_port"],
            observed=True,
            sort=False,
        ).size()

        blocks.append(
            interaction_statistics(
                service_counts,
                index,
            )
        )

    return np.concatenate(
        blocks,
        axis=1,
    ).astype(np.float32)

FEATURE_DIM = 382

BLOCK_SLICES = {
    "distribution": slice(0, 242),
    "rhythm": slice(242, 342),
    "context": slice(342, 382),
}

def extract_features(
    flows: pd.DataFrame,
    hosts: list[str],
    start: float,
    end: float,
) -> np.ndarray:
    """Полное исходное представление TRACE."""

    if end <= start:
        raise ValueError("Invalid time window")

    window = flows.loc[
        (flows["ts"] >= start)
        & (flows["ts"] < end)
    ]

    distribution = distribution_features(
        window, hosts
    )

    rhythm = rhythm_features(
        window, hosts, start, end
    )

    context = context_features(
        window, hosts
    )

    features = np.concatenate(
        [distribution, rhythm, context],
        axis=1,
    ).astype(np.float32)

    if features.shape != (len(hosts), FEATURE_DIM):
        raise ValueError(
            f"Unexpected shape: {features.shape}"
        )

    if not np.isfinite(features).all():
        raise ValueError("Non-finite TRACE features")

    return features

import torch
from torch import nn
from torch.nn import functional as F

BRANCH_DIM = 128

class FeatureBranch(nn.Module):
    """Специализированный энкодер группы признаков."""

    def __init__(self, input_dim: int):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(192, BRANCH_DIM),
            nn.LayerNorm(BRANCH_DIM),
        )

    def forward(self, x):
        return self.network(x)

class TraceEncoder(nn.Module):
    """Общий энкодер индивидуальных представлений хостов."""

    def __init__(self):
        super().__init__()

        self.distribution = FeatureBranch(242)
        self.rhythm = FeatureBranch(100)
        self.context = FeatureBranch(40)

        self.gate = nn.Sequential(
            nn.Linear(BRANCH_DIM * 3, 96),
            nn.GELU(),
            nn.Linear(96, 3),
        )

        self.projection = nn.Sequential(
            nn.Linear(BRANCH_DIM * 3, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(384, DIM),
        )

    def forward(self, x, return_weights=False):
        if x.ndim != 2 or x.shape[1] != FEATURE_DIM:
            raise ValueError(
                f"Invalid input shape: {x.shape}"
            )

        distribution = self.distribution(
            x[:, BLOCK_SLICES["distribution"]]
        )

        rhythm = self.rhythm(
            x[:, BLOCK_SLICES["rhythm"]]
        )

        context = self.context(
            x[:, BLOCK_SLICES["context"]]
        )

        combined = torch.cat(
            [distribution, rhythm, context],
            dim=1,
        )

        weights = F.softmax(
            self.gate(combined),
            dim=1,
        )

        weighted = torch.cat([
            distribution * weights[:, 0:1],
            rhythm * weights[:, 1:2],
            context * weights[:, 2:3],
        ], dim=1)

        embedding = self.projection(weighted)

        embedding = F.normalize(
            embedding,
            p=2,
            dim=1,
        )

        if return_weights:
            return embedding, weights

        return embedding
