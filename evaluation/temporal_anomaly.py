"""Обнаружение аномальных изменений хоста между временными окнами (issue #21).

Ключевой сигнал — переходы между кластерами в разные окна: хосты, которые были в
одной группе, а в следующем окне оказались в другой, в шуме или образовали
нестабильное сопоставление. Метки HDBSCAN произвольны, поэтому кластеры разных
окон сначала сопоставляются one-to-one по суммарному пересечению общих хостов
(венгерский алгоритм). Жадный выбор «самого большого пересечения первым» мог
пропустить пару, которая вместе сохраняла бы больше хостов.

Это эвристика «подозрительного изменения», а не доказательство атаки: переход
может означать и легитимную смену поведения. Интерпретация требует контекста.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from evaluation.clustering import (DEFAULT_METRIC, DEFAULT_MIN_CLUSTER_SIZE,
                                   DEFAULT_MIN_SAMPLES, cluster_embeddings)

NOISE = -1
TRANSITION_TYPES = (
    "stable", "changed", "to_noise", "from_noise", "noise_noise", "missing",
)


def match_clusters(before: np.ndarray, after: np.ndarray) -> dict[int, int]:
    """Оптимально сопоставить метки кластеров двух окон по общим хостам.

    Строится матрица пересечений ``cluster_before × cluster_after``, затем
    венгерский алгоритм максимизирует суммарное число сохранённых хостов при
    условии one-to-one. Шум ``-1`` в сопоставлении не участвует.
    """
    b_labels = sorted(set(int(x) for x in before[before != NOISE]))
    a_labels = sorted(set(int(x) for x in after[after != NOISE]))
    if not b_labels or not a_labels:
        return {}

    overlap = np.zeros((len(b_labels), len(a_labels)), dtype=int)
    b_pos = {label: index for index, label in enumerate(b_labels)}
    a_pos = {label: index for index, label in enumerate(a_labels)}
    valid = (before != NOISE) & (after != NOISE)
    for b, a in zip(before[valid], after[valid]):
        overlap[b_pos[int(b)], a_pos[int(a)]] += 1

    # linear_sum_assignment минимизирует стоимость, поэтому максимизируем
    # суммарное пересечение через отрицательную матрицу.
    rows, columns = linear_sum_assignment(-overlap)
    mapping: dict[int, int] = {}
    for row, column in zip(rows, columns):
        if overlap[row, column] > 0:
            mapping[b_labels[int(row)]] = a_labels[int(column)]
    return mapping


def _transition_type(before: int, after: int, mapping: dict[int, int]) -> str:
    if before == NOISE and after == NOISE:
        return "noise_noise"
    if before == NOISE:
        return "from_noise"
    if after == NOISE:
        return "to_noise"
    if mapping.get(before) == after:
        return "stable"
    return "changed"


def detect_cluster_transitions(
    emb_before: pd.DataFrame,
    emb_after: pd.DataFrame,
    *,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    min_samples: int | None = DEFAULT_MIN_SAMPLES,
    metric: str = DEFAULT_METRIC,
) -> tuple[dict, pd.DataFrame]:
    """Сравнить кластерные назначения двух окон и вернуть сводку + per-host transitions.

    Возвращает (summary, transitions), где transitions индексирован host_id и содержит
    колонки cluster_before, cluster_after, mapped_after, transition_type, is_anomalous.
    """
    _, assign_before = cluster_embeddings(emb_before, min_cluster_size=min_cluster_size,
                                          min_samples=min_samples, metric=metric)
    _, assign_after = cluster_embeddings(emb_after, min_cluster_size=min_cluster_size,
                                         min_samples=min_samples, metric=metric)

    common = assign_before.index.intersection(assign_after.index).sort_values()
    before = assign_before.loc[common, "cluster"].to_numpy(dtype=int)
    after = assign_after.loc[common, "cluster"].to_numpy(dtype=int)
    mapping = match_clusters(before, after)

    types = np.array([_transition_type(b, a, mapping) for b, a in zip(before, after)], dtype=object)
    mapped = np.array([mapping.get(int(b), NOISE) if b != NOISE else NOISE for b in before], dtype=int)
    is_anomalous = np.isin(types, ["changed", "to_noise", "from_noise"])

    transitions = pd.DataFrame({
        "cluster_before": before,
        "cluster_after": after,
        "mapped_after": mapped,
        "transition_type": types,
        "is_anomalous": is_anomalous,
    }, index=common)
    transitions.index.name = "host_id"

    compared = len(common)
    counts = {t: int((types == t).sum()) for t in TRANSITION_TYPES if t != "missing"}
    anomalous = int(is_anomalous.sum())
    summary = {
        "status": "ok",
        "n_common_hosts": compared,
        "n_compared_hosts": compared,
        "n_stable": counts["stable"],
        "n_changed": counts["changed"],
        "n_to_noise": counts["to_noise"],
        "n_from_noise": counts["from_noise"],
        "n_noise_noise": counts["noise_noise"],
        "n_anomalous_transitions": anomalous,
        "transition_rate": anomalous / compared if compared else None,
        "noise_emergence_rate": counts["to_noise"] / compared if compared else None,
        "cluster_mapping_size": len(mapping),
    }
    return summary, transitions
