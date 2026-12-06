"""Represent selected donor edges as shared sparse features in the cosine embedding."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from experiments.train85 import DEFAULT_DISK, TARGET, announce, evaluate_window, read_json, save_json
from experiments.train85_local import DEV
from experiments.train85_neural import load_vectors
from methods.mdtgr.dataset import ShardSet
from methods.mdtgr.infer import write_vectors

RECIPES = (
    ("edges-guarded", "Точечные соседи · строгий порог", .48, 1, .14),
    ("edges-balanced", "Точечные соседи · баланс", .63, 2, .22),
    ("edges-retrieval", "Точечные соседи · приоритет контактов", .78, 2, .31),
)
SIGNED_RECIPES = (
    ("edges-signed", "Соседи · притяжение и отталкивание", .46, 1, .17),
    ("edges-signed-wide", "Соседи · больше полезных замен", .55, 2, .24),
)


def assign_edges(base: np.ndarray, examples: np.ndarray, gain: float, max_out: int,
                 max_gap: float, signed: bool = False) -> list[tuple[int, int, float]]:
    query, accepted, replaced = examples[:, :3].astype(np.int64).T
    old = np.einsum("ij,ij->i", base[query], base[replaced])
    new = np.einsum("ij,ij->i", base[query], base[accepted])
    gap = np.maximum(old - new, 0)
    priority = np.log1p(examples[:, 3]) - 1.5 * gap
    chosen = []
    budgets = np.full(len(base), .85, dtype=np.float32)
    outward = np.zeros(len(base), dtype=int)
    seen: set[tuple[int, int]] = set()
    for i in np.argsort(-priority, kind="stable"):
        a, b = int(query[i]), int(accepted[i])
        c = int(replaced[i])
        key = tuple(sorted((a, b)))
        rejected = tuple(sorted((a, c)))
        if (a == b or key in seen or new[i] <= 0 or gap[i] > max_gap
                or outward[a] >= max_out or priority[i] <= 0):
            continue
        need = max((gap[i] + .018) / gain**2, .11)
        if signed:
            need = max(need * .5, .09)
            if a == c or b == c or rejected in seen or need > min(budgets[c], budgets[a] * .5):
                continue
        if need > min(budgets[a], budgets[b], .62):
            continue
        outward[a] += 1
        budgets[a] -= need
        budgets[b] -= need
        seen.add(key)
        chosen.append((a, b, float(need)))
        if signed:
            budgets[a] -= need
            budgets[c] -= need
            seen.add(rejected)
            chosen.append((a, c, -float(need)))
    return chosen


def sketch_edges(n_hosts: int, edges: list[tuple[int, int, float]], width: int = 768) -> np.ndarray:
    """Scatter signed edge codes and fill each host to approximately unit norm."""
    rng = np.random.default_rng(41)
    matrix = np.zeros((n_hosts, width), dtype=np.float32)
    energy = np.zeros(n_hosts, dtype=np.float32)
    for a, b, value in edges:
        index = rng.choice(width, 12, replace=False)
        signs = rng.choice([-1, 1], size=len(index))
        shared = signs * np.sqrt(abs(value) / len(index))
        matrix[a, index] += shared
        matrix[b, index] += shared if value > 0 else -shared
        energy[a] += abs(value)
        energy[b] += abs(value)
    # Independent dense filler holds the norm constant without adding a shared host attribute.
    filler = rng.choice([-1, 1], size=matrix.shape).astype(np.float32)
    matrix += filler * np.sqrt(np.maximum(1 - energy, 0) / width)[:, None]
    return normalize(matrix, copy=False)


def run(work: Path, refs: Path, out: Path, status: Path, state: dict, *, signed: bool = False) -> None:
    shards = ShardSet(work / "history" / "shards", cache_size=2)
    champion = out / "gate-preserve"
    ids, embeddings = load_vectors(shards, champion / "embeddings.csv", "train")
    base = embeddings.numpy()
    later = {window: load_vectors(shards, champion / f"{window}.csv", window) for window in DEV}
    examples = np.load(out / "swap-examples.npy")
    for key, label, gain, maximum, gap in (SIGNED_RECIPES if signed else RECIPES):
        if any(row["name"] == key for row in state["results"]):
            continue
        folder = out / key
        folder.mkdir(exist_ok=True)
        state.update(phase="scoring", candidate=key)
        save_json(status, state)
        pairs = assign_edges(base, examples, gain, maximum, gap, signed=signed)
        if not pairs:
            raise ValueError(f"{key}: нет подтверждённых пар соседей")
        edges = sketch_edges(shards.n_hosts, pairs, width=256 if signed else 768)
        np.savez_compressed(folder / "edges.npz", vectors=edges, pairs=np.asarray(pairs))
        announce(f"{label} · пар {len(pairs)}")
        source = write_vectors(folder / "embeddings.csv", ids, np.column_stack((base, gain * edges)))
        by_day = {}
        for window, ref in DEV.items():
            target = folder / f"{window}.json"
            if not target.is_file():
                hosts, values = later[window]
                pool = shards.shard(window).pool()
                vectors = write_vectors(folder / f"{window}.csv", hosts,
                                        np.column_stack((values.numpy(), gain * edges[pool])))
                result = evaluate_window(source, vectors, refs / ref, refs / "validation", ref,
                                         include_diagnostics=False)
                save_json(target, result)
            by_day[window] = read_json(target)
            announce(f"{label} · день {window[-2:]} · Score {by_day[window]['score']:.2f}")
        score = sum(row["score"] for row in by_day.values()) / len(by_day)
        state["results"].append({"name": key, "label": label, "epochs": None, "score": score,
                                 "edges": len(pairs), "by_day": by_day})
        save_json(status, state)
        announce(f"{label} · средний Score {score:.2f}")
        if score >= TARGET:
            state["phase"] = "target"
            save_json(status, state)
            return
    state["phase"] = "complete"
    save_json(status, state)


def main() -> None:
    root = DEFAULT_DISK / "PT_PROJECT_ML"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=root / "train85-day90")
    parser.add_argument("--references", type=Path, default=root / "late_test" / "reference")
    parser.add_argument("--signed", action="store_true")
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
                             for key, label, *_ in (SIGNED_RECIPES if args.signed else RECIPES) if key not in known]
        state["phase"] = "queued"
        save_json(status, state)
        with (args.work / "local.lock").open("a") as worker:
            fcntl.flock(worker, fcntl.LOCK_EX)
            with threadpool_limits(limits=2):
                try:
                    run(args.work, args.references, out, status, state, signed=args.signed)
                except Exception as exc:
                    state.update(phase="error", error=str(exc))
                    save_json(status, state)
                    raise


if __name__ == "__main__":
    main()
