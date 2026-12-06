"""Tune the winning local GCN with historical behavior and contact features."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from experiments.train85 import DEFAULT_DISK, announce, evaluate_window, fingerprint, read_json, save_json
from experiments.train85_local import DEV, FIT

# The first three weights are the GCN's anchor, host code and dynamic block.
# The last two are behavior history and contact history.
PROFILES = {
    "weights": ("GCN · веса блоков", (1.55, 1.3, 1.25, 0.0, 0.0)),
    "behavior": ("GCN · история поведения", (0.85, 1.4, 1.1, 1.0, 0.0)),
    "contacts": ("GCN · история контактов", (1.0, 1.25, 0.95, 0.0, 0.85)),
    "mixed": ("GCN · обе истории", (0.85, 1.15, 0.95, 0.9, 0.75)),
    "contact-heavy": ("GCN · приоритет истории контактов", (0.85, 1.0, 0.8, 0.8, 1.45)),
    "behavior-heavy": ("GCN · приоритет истории поведения", (0.8, 1.1, 0.85, 1.5, 0.65)),
    "novel": ("GCN · новые контакты в истории", (0.9, 1.1, 0.9, 0.85, 0.95)),
}


def log_contacts(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    matrix = matrix.copy()
    matrix.data = np.log1p(matrix.data)
    return normalize(matrix, copy=False)


def build_history(shards, path: Path) -> dict[str, np.ndarray]:
    if path.is_file():
        with np.load(path) as cache:
            return {key: cache[key] for key in cache.files}
    announce("Калибровка · строю историю только из дней 03–13")
    source = shards.shard("train")
    source_contacts = source.contacts
    historical = sparse.csr_matrix(source_contacts.shape, dtype=np.float32)
    behavior = np.zeros_like(source.behavior)
    activity = np.zeros(shards.n_hosts, dtype=np.float32)
    for i, window in enumerate(FIT):
        day = shards.shard(window)
        weight = 2 ** ((i + 1 - len(FIT)) / 5)
        behavioral_day = normalize(day.behavior)
        behavioral_day[~day.evaluable] = 0.0
        behavior += weight * behavioral_day
        activity += weight * day.evaluable
        historical += log_contacts(day.contacts) * weight
    behavior = behavior / np.maximum(activity[:, None], 1e-6)
    history_contacts = normalize(historical)
    source_profiles = log_contacts(source_contacts)
    document_frequency = np.asarray((historical != 0).sum(axis=0)).ravel()
    idf = np.sqrt(np.log1p(shards.n_hosts / np.maximum(document_frequency, 1))).astype(np.float32)

    def project(target: sparse.csr_matrix) -> np.ndarray:
        donor = normalize(source_profiles.multiply(idf).tocsr())
        target = normalize(target.multiply(idf).tocsr())
        mixed = normalize(target + 0.45 * donor)
        dims = min(96, mixed.shape[0] - 1, mixed.shape[1] - 1)
        compressed = TruncatedSVD(n_components=dims, n_iter=6, random_state=0).fit_transform(mixed)
        return normalize(compressed).astype(np.float32)

    was_known = source_contacts.copy()
    was_known.data[:] = 1
    novel = historical - historical.multiply(was_known)
    novel.eliminate_zeros()
    result = {"behavior": normalize(behavior), "contacts": project(history_contacts),
              "novel": project(novel.tocsr())}
    np.savez(path, **result)
    return result


def encode_blocks(shards, model, windows: list[str]) -> dict[str, tuple[np.ndarray, ...]]:
    import torch
    from methods.mdtgr.dataset import window_tensors

    blocks = {}
    with torch.no_grad():
        for window in windows:
            tensors = window_tensors(shards.shard(window))
            dynamic, code = model.encode(tensors)
            blocks[window] = (normalize(tensors.anchor.numpy()), code.numpy(), dynamic.numpy())
    return blocks


def vectors_for(blocks: tuple[np.ndarray, ...], weights: tuple[float, ...]) -> np.ndarray:
    return np.concatenate([value * weight for value, weight in zip(blocks, weights) if weight], axis=1)


def run(work: Path, refs: Path, screening_only: bool = False) -> None:
    import torch
    from methods.mdtgr.dataset import ShardSet
    from methods.mdtgr.infer import load_checkpoint, write_vectors

    torch.set_num_threads(2)
    out = work / "local" / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    status = out / "status.json"
    checkpoint = work / "local" / "gated-contrastive" / "last.pt"
    digest = fingerprint(checkpoint)
    plans = [{"name": f"tune-{key}", "label": label, "epochs": None} for key, (label, _) in PROFILES.items()]
    state = read_json(status) if status.is_file() else {
        "phase": "preparing", "results": [], "screened": {}, "checkpoint_sha256": digest, "recipes": plans}
    if state["checkpoint_sha256"] != digest:
        raise ValueError("Чекпойнт GCN изменился после начала подбора")
    save_json(status, state)
    shards = ShardSet(work / "history" / "shards", cache_size=3)
    history = build_history(shards, out / "history.npz")
    blocks = encode_blocks(shards, load_checkpoint(checkpoint), ["train", *DEV])
    pools = {window: shards.shard(window).pool() for window in DEV}
    host_names = {window: [shards.hosts[i] for i in pool] for window, pool in pools.items()}

    def score_profile(key: str, window: str) -> dict:
        folder = out / key
        folder.mkdir(exist_ok=True)
        result = folder / f"{window}.json"
        if result.is_file():
            return read_json(result)
        weights = PROFILES[key][1]
        contact_key = "novel" if key == "novel" else "contacts"
        extra = (history["behavior"], history[contact_key])
        source = folder / "embeddings.csv"
        if not source.is_file():
            write_vectors(source, shards.hosts, vectors_for((*blocks["train"], *extra), weights))
        later = write_vectors(folder / f"{window}.csv", host_names[window],
                              vectors_for((*blocks[window], *extra), weights)[pools[window]])
        label = DEV[window]
        report = evaluate_window(source, later, refs / label, refs / "validation", label,
                                 include_diagnostics=False)
        save_json(result, report)
        announce(f"Калибровка · {PROFILES[key][0]} · день {window[-2:]} · Score {report['score']:.2f}")
        return report

    state["phase"] = "screening"
    for key in PROFILES:
        state["candidate"] = f"tune-{key}"
        save_json(status, state)
        state["screened"][key] = score_profile(key, "test_day14")["score"]
        save_json(status, state)
    if screening_only:
        return
    shortlist = sorted(PROFILES, key=state["screened"].__getitem__, reverse=True)[:3]
    evaluated = {row["name"] for row in state["results"]}
    state["phase"] = "scoring"
    for key in shortlist:
        name = f"tune-{key}"
        if name in evaluated:
            continue
        state["candidate"] = name
        save_json(status, state)
        by_day = {window: score_profile(key, window) for window in DEV}
        score = sum(item["score"] for item in by_day.values()) / len(by_day)
        label, weights = PROFILES[key]
        state["results"].append({"name": name, "label": label, "score": score, "weights": weights,
                                 "by_day": by_day, "epochs": None})
        state["best"] = max(state["results"], key=lambda row: row["score"])
        save_json(status, state)
        announce(f"Калибровка · {label} · средний Score {score:.2f}")
    state["phase"] = "complete"
    save_json(status, state)


def fine_tune(work: Path, refs: Path) -> None:
    import torch
    from methods.mdtgr.dataset import ShardSet
    from methods.mdtgr.infer import load_checkpoint, write_vectors
    from methods.mdtgr.train import TrainConfig, train

    torch.set_num_threads(2)
    tuning = work / "local" / "tuning"
    folder = tuning / "fine-tune"
    folder.mkdir(exist_ok=True)
    status = tuning / "status.json"
    state = read_json(status)
    label = "GCN · дообучение выбора соседей"
    name = "tune-donor"
    if any(row["name"] == name for row in state["results"]):
        return
    if not any(row["name"] == name for row in state["recipes"]):
        state["recipes"].append({"name": name, "label": label, "epochs": 16})
    state.update(phase="training", candidate=name)
    save_json(status, state)
    shards = ShardSet(work / "history" / "shards", cache_size=3)
    original = work / "local" / "gated-contrastive" / "last.pt"
    base = load_checkpoint(original)
    checkpoint = folder / "last.pt"
    cfg = TrainConfig(episodes=list(FIT), epochs=16, anchors=384, lr=3e-4, tau=0.7,
                      architecture="gated_graph", weights=(1.0, 1.4, 1.1), donor_weight=0.23,
                      identity_weight=0.14, link_weight=0.08)
    if not (folder / "history.json").is_file():
        history: list[dict] = []

        def update(row: dict) -> None:
            history.append(row)
            save_json(folder / "progress.json", {"epochs": cfg.epochs, "history": history})

        announce(f"{label} · {cfg.epochs} эпох")
        from experiments.train85 import day_window

        train(shards, cfg, folder, holdout_start=day_window(14)[0], on_epoch=update,
              initialize=lambda model: model.load_state_dict(base.state_dict()))
    state["phase"] = "scoring"
    save_json(status, state)
    blocks = encode_blocks(shards, load_checkpoint(checkpoint), ["train", *DEV])
    history_features = build_history(shards, tuning / "history.npz")
    selected = state["best"]
    contact_key = "novel" if selected["name"] == "tune-novel" else "contacts"
    extras = (history_features["behavior"], history_features[contact_key])
    trials = []
    for mode, weights in (("base", (*cfg.weights, 0.0, 0.0)), ("history", tuple(selected["weights"]))):
        target = folder / mode
        target.mkdir(exist_ok=True)
        source = write_vectors(target / "embeddings.csv", shards.hosts,
                               vectors_for((*blocks["train"], *extras), weights))
        by_day = {}
        for window, key in DEV.items():
            report = target / f"{window}.json"
            if report.is_file():
                by_day[window] = read_json(report)
                continue
            pool = shards.shard(window).pool()
            later = write_vectors(target / f"{window}.csv", [shards.hosts[i] for i in pool],
                                  vectors_for((*blocks[window], *extras), weights)[pool])
            result = evaluate_window(source, later, refs / key, refs / "validation", key,
                                     include_diagnostics=False)
            save_json(report, result)
            by_day[window] = result
            announce(f"{label} · {mode} · день {window[-2:]} · Score {result['score']:.2f}")
        score = sum(row["score"] for row in by_day.values()) / len(by_day)
        trials.append({"score": score, "by_day": by_day, "weights": weights, "profile": mode})
    best = max(trials, key=lambda row: row["score"])
    state["results"].append({"name": name, "label": label, "epochs": cfg.epochs, "trials": trials,
                             "checkpoint": str(checkpoint), **best})
    state["best"] = max(state["results"], key=lambda row: row["score"])
    state["phase"] = "complete"
    save_json(status, state)
    announce(f"{label} · средний Score {best['score']:.2f}")


def main() -> None:
    root = DEFAULT_DISK / "PT_PROJECT_ML"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=root / "train85-day90")
    parser.add_argument("--references", type=Path, default=root / "late_test" / "reference")
    parser.add_argument("--screening-only", action="store_true")
    parser.add_argument("--fine-tune", action="store_true")
    args = parser.parse_args()
    with (args.work / "local.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("локальный подбор уже запущен")
        with threadpool_limits(limits=2):
            try:
                if args.fine_tune:
                    fine_tune(args.work, args.references)
                else:
                    run(args.work, args.references, args.screening_only)
            except Exception as exc:
                status = args.work / "local" / "tuning" / "status.json"
                if status.is_file():
                    save_json(status, {**read_json(status), "phase": "error", "error": str(exc)})
                raise


if __name__ == "__main__":
    main()
