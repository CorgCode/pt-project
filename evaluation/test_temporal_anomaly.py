import numpy as np
import pandas as pd

from evaluation.temporal_anomaly import detect_cluster_transitions, match_clusters


def _stable_windows(rng, n_per_group=40):
    centers = np.array([[6.0, 0.0, 0.0, 0.0], [0.0, 6.0, 0.0, 0.0], [0.0, 0.0, 6.0, 0.0]])
    train_parts, test_parts = [], []
    for c in centers:
        train_parts.append(rng.normal(c, 0.2, size=(n_per_group, 4)))
        test_parts.append(rng.normal(c, 0.2, size=(n_per_group, 4)))
    index = [f"h{i}" for i in range(3 * n_per_group)]
    return pd.DataFrame(np.vstack(train_parts), index=index), pd.DataFrame(np.vstack(test_parts), index=index)


def test_stable_clusters_have_low_transition_rate():
    rng = np.random.default_rng(0)
    train, test = _stable_windows(rng)
    summary, transitions = detect_cluster_transitions(train, test, min_cluster_size=10, min_samples=5)

    assert summary["status"] == "ok"
    assert summary["n_common_hosts"] == len(train)
    assert summary["transition_rate"] < 0.2
    assert summary["n_stable"] > summary["n_anomalous_transitions"]
    assert set(transitions["transition_type"]).issubset(
        {"stable", "changed", "to_noise", "from_noise", "noise_noise"})
    assert transitions["is_anomalous"].dtype == bool


def test_cluster_change_is_detected():
    rng = np.random.default_rng(1)
    train, test = _stable_windows(rng, n_per_group=30)
    # Перемещаем группу хостов в другой центр — это подозрительный переход.
    moved = list(range(30))
    test.iloc[moved] = rng.normal([0.0, 0.0, 6.0, 0.0], 0.2, size=(30, 4))

    summary, transitions = detect_cluster_transitions(train, test, min_cluster_size=8, min_samples=3)

    # Перемещение 30 хостов в другой центр вызывает структурное изменение:
    # кластеры сливаются/пересопоставляются, поэтому аномальными могут быть
    # перемещённые хосты или хосты целевого кластера — проверяем факт перехода.
    assert summary["status"] == "ok"
    assert summary["n_anomalous_transitions"] >= 20
    assert summary["transition_rate"] > 0.1
    affected = set(transitions.index[transitions["is_anomalous"]])
    moved_ids = {f"h{i}" for i in moved}
    target_ids = {f"h{i}" for i in range(60, 90)}
    assert affected & (moved_ids | target_ids)


def test_matching_maximizes_total_overlap_not_first_greedy_pair():
    # Матрица пересечений:
    #   before 0: after 0 = 5, after 1 = 4
    #   before 1: after 0 = 4, after 1 = 0
    # Жадный выбор берёт (0, 0) = 5 и теряет before 1, сохраняя 5 хостов.
    # Оптимальное one-to-one сопоставление берёт (0, 1) и (1, 0) — 8 хостов.
    before = np.array([0] * 5 + [0] * 4 + [1] * 4)
    after = np.array([0] * 5 + [1] * 4 + [0] * 4)

    assert match_clusters(before, after) == {0: 1, 1: 0}


def test_noise_is_not_matched_to_a_cluster():
    before = np.array([0, 0, -1])
    after = np.array([0, 0, 1])

    assert match_clusters(before, after) == {0: 0}