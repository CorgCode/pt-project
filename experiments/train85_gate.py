"""Learn host-specific strengths for the forecast residual from past windows."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from experiments.train85 import DEFAULT_DISK, announce, evaluate_window, read_json, save_json
from experiments.train85_local import DEV, FIT
from experiments.train85_merge import teacher_targets
from experiments.train85_neural import load_vectors
from methods.mdtgr.dataset import ShardSet
from methods.mdtgr.infer import write_vectors

GAINS = np.asarray([.0, .18, .29, .43, .62], dtype=np.float32)
PROFILES = {
    "gate-preserve": ("Адаптивные соседи · приоритет поведения", .90, .11),
    "gate-balance": ("Адаптивные соседи · баланс", .55, .08),
    "gate-forecast": ("Адаптивные соседи · приоритет прогноза", .30, .06),
}


def closest(similarity: np.ndarray, own: np.ndarray, k: int) -> np.ndarray:
    similarity[np.arange(len(own)), own] = -np.inf
    return np.argpartition(-similarity, k - 1, axis=1)[:, :k]


def evaluate_gains(base: np.ndarray, residual: np.ndarray, shards: ShardSet, contacts: sparse.csr_matrix,
                   teacher: sparse.csr_matrix, cache: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if cache.is_file():
        with np.load(cache) as opened:
            return opened["forecast"], opened["behavior"], opened["count"]
    quality = np.zeros((shards.n_hosts, len(GAINS)), dtype=np.float32)
    preservation = np.zeros_like(quality)
    exposures = np.zeros(shards.n_hosts, dtype=np.int32)
    for window in FIT:
        shard = shards.shard(window)
        pool = shard.pool()
        matrix = contacts[pool]
        target = teacher[pool]
        behavior = normalize(shard.behavior[pool])
        k = min(10, len(pool) - 1)
        if k < 1:
            continue
        for start in range(0, len(pool), 192):
            end = min(start + 192, len(pool))
            rows = np.arange(start, end)
            own = rows
            destinations = pool[rows]
            behavior_top = closest(behavior[rows] @ behavior.T, own, k)
            primary = base[destinations] @ base[pool].T
            extra = residual[destinations] @ residual[pool].T
            for i, gain in enumerate(GAINS):
                sim = (primary + gain**2 * extra) / (1.0 + gain**2)
                top = closest(sim, own, k)
                votes = np.take_along_axis(sim, top, axis=1).clip(min=0)
                neighbors = sparse.csr_matrix((votes.ravel(), (np.repeat(np.arange(len(rows)), k), top.ravel())),
                                              shape=(len(rows), len(pool)))
                raw_scores = (neighbors @ matrix).tocsr()
                preservation[destinations, i] += (top[:, :, None] == behavior_top[:, None, :]).any(2).mean(1)
                for j, row in enumerate(rows):
                    forecast = target.getrow(row)
                    if not forecast.nnz:
                        continue
                    prediction = raw_scores.getrow(j)
                    cols = prediction.indices
                    scores = prediction.data
                    blocked = matrix.getrow(row).indices
                    allowed = ~np.isin(cols, blocked)
                    eligible = cols[allowed]
                    scores = scores[allowed]
                    hit = np.isin(eligible, forecast.indices)
                    if hit.any():
                        best = scores[hit].max()
                        rank = 1 + (scores > best).sum() + ((scores == best).sum() - 1) / 2
                        quality[pool[row], i] += 1 / rank
            exposures[destinations] += 1
        announce(f"Адаптивные соседи · учебный день {window[-2:]} обработан")
    with cache.with_suffix(".part").open("wb") as stream:
        np.savez(stream, forecast=quality, behavior=preservation, count=exposures)
    cache.with_suffix(".part").replace(cache)
    return quality, preservation, exposures


def choose_gain(quality: np.ndarray, preservation: np.ndarray, count: np.ndarray,
                behavior_weight: float, shrink: float) -> np.ndarray:
    original = 2
    reward = quality + behavior_weight * preservation
    reward -= np.abs(GAINS - GAINS[original])[None, :] * (1 + count[:, None] * shrink)
    winner = reward.argmax(axis=1)
    evidence = np.clip(count / (count + 3.0), 0, 1)
    return (GAINS[original] + evidence * (GAINS[winner] - GAINS[original])).astype(np.float32)


def run(work: Path, refs: Path, out: Path, state: dict, status: Path) -> None:
    shards = ShardSet(work / "history" / "shards", cache_size=2)
    times = shards.manifest["window_times"]
    if any(times[name][1] > times["test_day14"][0] for name in FIT):
        raise ValueError("Учебные окна пересекают начало оценки")
    original = work / "local" / "neural" / "linear-rank"
    merge = work / "local" / "merge"
    ids, base_tensor = load_vectors(shards, original / "embeddings.csv", "train")
    base = base_tensor.numpy()
    code = normalize(torch.load(merge / "merge-conservative" / "code.pt", weights_only=True).numpy())
    contacts = sparse.load_npz(merge / "source-contacts.npz").tocsr()
    posterior = sparse.load_npz(work / "local" / "forecast" / "posterior.npz").tocsr()
    teacher = teacher_targets(posterior, contacts, 4)
    state["phase"] = "preparing"
    save_json(status, state)
    quality, preservation, count = evaluate_gains(base, code, shards, contacts, teacher, out / "evidence.npz")
    later = {window: load_vectors(shards, original / f"{window}.csv", window) for window in DEV}
    for name, (label, behavior_weight, shrink) in PROFILES.items():
        if any(row["name"] == name for row in state["results"]):
            continue
        folder = out / name
        folder.mkdir(exist_ok=True)
        state.update(phase="scoring", candidate=name)
        save_json(status, state)
        gain = choose_gain(quality, preservation, count, behavior_weight, shrink)
        np.save(folder / "gain.npy", gain)
        source = write_vectors(folder / "embeddings.csv", ids, np.column_stack((base, code * gain[:, None])))
        by_day = {}
        for window, key in DEV.items():
            report = folder / f"{window}.json"
            if not report.is_file():
                hosts, values = later[window]
                pool = shards.shard(window).pool()
                vectors = write_vectors(folder / f"{window}.csv", hosts,
                                        np.column_stack((values.numpy(), code[pool] * gain[pool, None])))
                save_json(report, evaluate_window(source, vectors, refs / key, refs / "validation", key,
                                                 include_diagnostics=False))
            by_day[window] = read_json(report)
            announce(f"{label} · день {window[-2:]} · Score {by_day[window]['score']:.2f}")
        score = sum(row["score"] for row in by_day.values()) / len(DEV)
        state["results"].append({"name": name, "label": label, "epochs": None, "score": score, "by_day": by_day})
        save_json(status, state)
        announce(f"{label} · средний Score {score:.2f}")
    state["phase"] = "complete"
    save_json(status, state)


def main() -> None:
    root = DEFAULT_DISK / "PT_PROJECT_ML"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=root / "train85-day90")
    parser.add_argument("--references", type=Path, default=root / "late_test" / "reference")
    args = parser.parse_args()
    out = args.work / "local" / "merge"
    status = out / "status.json"
    with (out / "run.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("объединение уже запущено")
        state = read_json(status)
        known = {row["name"] for row in state["recipes"]}
        state["recipes"] += [{"name": key, "label": label, "epochs": None}
                             for key, (label, _, _) in PROFILES.items() if key not in known]
        state["phase"] = "queued"
        save_json(status, state)
        with (args.work / "local.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with threadpool_limits(limits=2):
                try:
                    run(args.work, args.references, out, state, status)
                except Exception as exc:
                    state.update(phase="error", error=str(exc))
                    save_json(status, state)
                    raise


if __name__ == "__main__":
    main()
