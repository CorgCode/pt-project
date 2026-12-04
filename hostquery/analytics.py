"""Аналитика сохранённых эмбеддингов: кластеры и переходы между окнами.

Модуль не обучает эмбеддинги и не пишет артефакты. Он берёт уже сохранённые
векторы из `Dataset` и вызывает общую реализацию #21:
`evaluation.clustering` и `evaluation.temporal_anomaly`. Это backend-маршрут
для продукта: результат отдаётся в JSON, а не только в отчёт эксперимента.

Группы HDBSCAN — это геометрия разбиения, а не роли хостов. Шум `-1` — отдельная
метка «хост не попал ни в одну группу», а не ещё одна нормальная группа.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.clustering import (DEFAULT_METRIC, DEFAULT_MIN_CLUSTER_SIZE,
                                   DEFAULT_MIN_SAMPLES, RANDOM_DRAWS,
                                   cluster_embeddings, compare_with_random,
                                   random_baseline)
from evaluation.temporal_anomaly import NOISE, detect_cluster_transitions
from hostquery import groups, temporal
from hostquery.errors import HostQueryError
from hostquery.store import Dataset

__all__ = ["clusters", "transitions", "DEFAULT_METRIC", "DEFAULT_MIN_CLUSTER_SIZE",
           "DEFAULT_MIN_SAMPLES"]


def _frame(dataset: Dataset) -> pd.DataFrame:
    """Матрица host × emb_* с тем же порядком хостов, что и в Dataset."""
    columns = [f"emb_{index}" for index in range(dataset.dim)]
    return pd.DataFrame(dataset.vectors, index=pd.Index(dataset.ids, name="host_id"),
                        columns=columns)


def _check_params(n_hosts: int, min_cluster_size: int, min_samples: int | None,
                  metric: str) -> None:
    """Проверить параметры HDBSCAN до запуска и вернуть понятную ошибку 400."""
    if isinstance(min_cluster_size, bool) or not isinstance(min_cluster_size, int):
        raise HostQueryError("min_cluster_size должно быть целым >= 2")
    if min_cluster_size < 2:
        raise HostQueryError("min_cluster_size должно быть >= 2")
    if min_cluster_size > n_hosts:
        raise HostQueryError(
            f"min_cluster_size={min_cluster_size} больше числа хостов ({n_hosts})",
            hint="уменьшите min_cluster_size или выберите набор с большим числом хостов")
    if min_samples is not None:
        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
            raise HostQueryError("min_samples должно быть целым >= 1 или пустым")
    if metric not in {"cosine", "euclidean"}:
        raise HostQueryError("metric должно быть 'cosine' или 'euclidean'")


def _clustered(dataset: Dataset, *, min_cluster_size: int, min_samples: int | None,
               metric: str, seed: int) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    _check_params(dataset.n, min_cluster_size, min_samples, metric)
    frame = _frame(dataset)
    try:
        details, assignments = cluster_embeddings(
            frame, min_cluster_size=min_cluster_size, min_samples=min_samples,
            metric=metric, seed=seed)
    except ValueError as exc:
        raise HostQueryError(f"кластеризация невозможна: {exc}") from None
    return details, assignments, frame


def clusters(dataset: Dataset, *, min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
             min_samples: int | None = DEFAULT_MIN_SAMPLES, metric: str = DEFAULT_METRIC,
             seed: int = 0, n_draws: int = RANDOM_DRAWS) -> dict:
    """HDBSCAN-разбиение сохранённого эмбеддинга и метрики его геометрии.

    Возвращает метки в порядке хостов `Dataset`, размеры групп, профили, 2D-проекцию
    и сравнение с случайным разбиением той же формы. В общий scoreboard эти метрики
    не входят: они описывают только геометрию, а не роли или атаки.
    """
    details, assignments, frame = _clustered(
        dataset, min_cluster_size=min_cluster_size, min_samples=min_samples,
        metric=metric, seed=seed)

    baseline = random_baseline(frame, assignments, metric=metric, seed=seed,
                               n_draws=n_draws)
    report = compare_with_random(details, baseline)
    labels = assignments["cluster"].to_numpy(dtype=int)
    n_clusters = int(details["n_clusters"])
    sizes = [int((labels == label).sum()) for label in range(n_clusters)]
    profiles = [groups.profile(dataset, labels.tolist(), label, top=3)
                for label in range(n_clusters)]
    projection = groups.project(dataset) if dataset.dim >= 2 else None

    warnings = [
        "HDBSCAN-кластеры описывают геометрию эмбеддинга, а не роли хостов; "
        "шум -1 — не группа.",
        "silhouette и Davies–Bouldin не входят в общий scoreboard и не доказывают "
        "семантику групп.",
    ]
    if dataset.dim < 2:
        warnings.append("у вектора одна координата — 2D-проекции нет")

    return {
        "algorithm": details["algorithm"],
        "metric": details["metric"],
        "min_cluster_size": int(min_cluster_size),
        "min_samples": min_samples,
        "seed": int(seed),
        "n_hosts": dataset.n,
        "n_clusters": n_clusters,
        "n_noise": int(details["n_noise"]),
        "noise_fraction": details["noise_fraction"],
        "clustered_fraction": details["clustered_fraction"],
        "sizes": sizes,
        "labels": [int(label) for label in labels],
        "items": [{"id": host, "cluster": int(label)}
                  for host, label in zip(dataset.ids, labels)],
        "profiles": profiles,
        "projection": projection,
        "silhouette": details["silhouette"],
        "davies_bouldin": details["davies_bouldin"],
        "random_baseline": baseline,
        "delta_silhouette_vs_random": report["delta_silhouette_vs_random"],
        "delta_davies_bouldin_vs_random": report["delta_davies_bouldin_vs_random"],
        "warnings": warnings,
    }


def _window_frames(before: Dataset, after: Dataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Привести два окна к одной шкале, как в `changes`, и вернуть их матрицы."""
    if before.kind != after.kind:
        raise HostQueryError("окна разного формата: сравнивать трафик с готовыми векторами нельзя")
    if before.dim != after.dim:
        raise HostQueryError(f"размерности окон различаются ({before.dim} и {after.dim})")
    if before.kind == "flows":
        left, _, right, _ = temporal._prepared(before, after)
        columns = [f"emb_{index}" for index in range(before.dim)]
        return (
            pd.DataFrame(left, index=pd.Index(before.ids, name="host_id"), columns=columns),
            pd.DataFrame(right, index=pd.Index(after.ids, name="host_id"), columns=columns),
        )
    return _frame(before), _frame(after)


def _cluster_mapping(transitions: pd.DataFrame) -> list[dict]:
    """Пары сопоставленных кластеров и число хостов, реально оставшихся в паре.

    ``mapped_after`` — это ожидаемая метка после сопоставления, а не фактическая.
    Поэтому брать все строки с ``mapped_after != NOISE`` нельзя: туда попадут хосты,
    которые ушли в другой кластер. Overlap пары — только хосты, у которых фактическая
    ``cluster_after`` совпала с ``mapped_after`` (тип ``stable``).
    """
    stable = transitions[(transitions["mapped_after"] != NOISE)
                         & (transitions["cluster_after"] == transitions["mapped_after"])]
    if stable.empty:
        return []
    counts = stable.groupby(["cluster_before", "mapped_after"], sort=True).size()
    return [{"before": int(before), "after": int(after), "overlap": int(count)}
            for (before, after), count in counts.items()]


def transitions(before: Dataset, after: Dataset, *,
                min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
                min_samples: int | None = DEFAULT_MIN_SAMPLES,
                metric: str = DEFAULT_METRIC) -> dict:
    """Переходы хостов между кластерами двух сохранённых окон.

    Кластеры окон сопоставляются one-to-one по суммарному пересечению (венгерский
    алгоритм), поэтому номера HDBSCAN не сравниваются напрямую. Каждый общий хост
    получает тип `stable`, `changed`, `to_noise`, `from_noise` или `noise_noise`.
    Это эвристика подозрительного изменения, а не доказательство атаки.
    """
    _check_params(before.n, min_cluster_size, min_samples, metric)
    _check_params(after.n, min_cluster_size, min_samples, metric)
    left, right = _window_frames(before, after)
    common = left.index.intersection(right.index)
    if len(common) < min_cluster_size:
        raise HostQueryError(
            f"общих хостов {len(common)}, а min_cluster_size={min_cluster_size}",
            hint="для переходов нужны одни и те же устройства в обоих окнах")

    try:
        summary, per_host = detect_cluster_transitions(
            left, right, min_cluster_size=min_cluster_size, min_samples=min_samples,
            metric=metric)
    except ValueError as exc:
        raise HostQueryError(f"переходы недоступны: {exc}") from None

    items = [{
        "id": str(host),
        "cluster_before": int(row["cluster_before"]),
        "cluster_after": int(row["cluster_after"]),
        "mapped_after": int(row["mapped_after"]),
        "transition_type": str(row["transition_type"]),
        "is_anomalous": bool(row["is_anomalous"]),
    } for host, row in per_host.iterrows()]

    warnings = [
        "переход кластера — сигнал изменения поведения, а не доказательство атаки; "
        "легитимная смена роли тоже выглядит как переход.",
        "номера кластеров HDBSCAN произвольны; сравниваются только сопоставленные группы.",
    ]
    return {
        **summary,
        "kind": before.kind,
        "n_before": before.n,
        "n_after": after.n,
        "cluster_mapping": _cluster_mapping(per_host),
        "items": items,
        "warnings": warnings,
    }
