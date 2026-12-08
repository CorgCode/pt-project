"""Run a serial, resumable search against the historical dev scoreboard."""
from __future__ import annotations

import argparse
import fcntl
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from experiments.train85 import DEFAULT_DISK, TARGET, announce, day_window, evaluate_window, read_json, save_json
from experiments.train85_local import DEV, FIT
from experiments.train85_tune import build_history, encode_blocks, log_contacts, vectors_for


@dataclass(frozen=True)
class Trial:
    name: str
    label: str
    blocks: tuple[str, ...]
    weights: tuple[float, ...]
    model: str = "gcn"


GCN = ("anchor", "code", "dynamic")
HISTORY = (*GCN, "behavior", "contacts")
DONOR = (*GCN, "behavior", "symmetric")
ENSEMBLE = (*HISTORY, "mlp-code", "mlp-dynamic")

TRIALS = (
    Trial("history-balance", "История · баланс", HISTORY, (.7, .95, .8, 1.5, .9)),
    Trial("history-contact", "История · вес контактов", HISTORY, (.7, .95, .8, 1.5, 1.25)),
    Trial("history-contact-max", "История · приоритет контактов", HISTORY, (.65, .85, .7, 1.45, 1.65)),
    Trial("history-behavior", "История · вес поведения", HISTORY, (.65, .85, .7, 1.95, .8)),
    Trial("history-dual", "История · поведение и контакты", HISTORY, (.75, 1.1, .85, 1.85, 1.2)),
    Trial("history-short", "Поведение · последние окна", (*GCN, "recent", "contacts"), (.75, 1.1, .85, 1.55, .8)),
    Trial("history-all", "Поведение · все учебные окна", (*GCN, "uniform", "contacts"), (.75, 1.1, .85, 1.55, .8)),
    Trial("history-split", "Поведение · короткая и длинная история",
          (*GCN, "recent", "uniform", "contacts"), (.7, 1.0, .8, .9, .95, .95)),
    Trial("symmetric-low", "Симметричный поиск доноров · малый вес", DONOR, (.8, 1.1, .85, 1.5, .55)),
    Trial("symmetric-mid", "Симметричный поиск доноров · средний вес", DONOR, (.8, 1.1, .85, 1.5, .9)),
    Trial("symmetric-high", "Симметричный поиск доноров · большой вес", DONOR, (.7, .95, .8, 1.5, 1.35)),
    Trial("symmetric-dual", "Два представления контактов", (*DONOR, "contacts"), (.7, .95, .85, 1.5, .9, .75)),
    Trial("symmetric-novel", "Доноры и повторяющиеся новые контакты",
          (*DONOR, "novel"), (.7, .95, .85, 1.5, .85, .8)),
    Trial("ensemble-light", "GCN + MLP · малый вес MLP", ENSEMBLE, (.8, 1.1, .85, 1.5, .75, .5, .45)),
    Trial("ensemble-mid", "GCN + MLP · средний вес MLP", ENSEMBLE, (.8, 1.0, .8, 1.5, .75, .8, .7)),
    Trial("ensemble-contacts", "GCN + MLP · прогноз контактов", ENSEMBLE, (.7, .9, .85, 1.4, 1.15, .7, .65)),
    Trial("ensemble-donors", "GCN + MLP · симметричные доноры",
          (*DONOR, "mlp-code", "mlp-dynamic"), (.75, 1.0, .8, 1.5, 1.0, .65, .7)),
    Trial("mlp-history", "MLP + история поведения и контактов", HISTORY, (.8, 1.15, .85, 1.6, .95), "mlp"),
    Trial("mlp-donors", "MLP + симметричные доноры", DONOR, (.8, 1.15, .85, 1.55, 1.0), "mlp"),
    Trial("donor-finetune-history", "Дообученная GCN + история", HISTORY, (.8, 1.1, .85, 1.5, .9), "donor"),
    Trial("donor-finetune-symmetric", "Дообученная GCN + симметричные доноры",
          DONOR, (.8, 1.0, .85, 1.55, 1.0), "donor"),
    Trial("donor-finetune-ensemble", "Дообученная GCN + MLP", ENSEMBLE,
          (.75, .95, .8, 1.55, .9, .7, .65), "donor"),
    Trial("donor-focus-history", "GCN · усиленный прогноз доноров", HISTORY,
          (.8, 1.1, .85, 1.55, .9), "focus"),
    Trial("donor-focus-symmetric", "Усиленный прогноз + симметричные доноры", DONOR,
          (.75, .95, .85, 1.6, 1.05), "focus"),
    Trial("donor-focus-ensemble", "Усиленная GCN + MLP", ENSEMBLE,
          (.75, .95, .8, 1.55, .95, .65, .6), "focus"),
    Trial("ranked-donors", "Доноры по рангу будущего контакта", (*GCN, "behavior", "ranked"),
          (.65, .85, .7, 1.95, .8)),
    Trial("ranked-donors-strong", "Доноры по рангу · усиленный блок", (*GCN, "behavior", "ranked"),
          (.65, .85, .7, 1.95, 1.35)),
    Trial("ranked-donors-blend", "Доноры по рангу + история контактов", (*HISTORY, "ranked"),
          (.65, .85, .7, 1.95, .6, .85)),
    Trial("neighbors-modes", "Соседи · режимы активности", (*GCN, "mode-behavior", "contacts"),
          (.65, .85, .7, 1.95, .8)),
    Trial("neighbors-adaptive", "Соседи · режимы и повторяемость контактов",
          (*GCN, "mode-behavior", "mode-contacts"), (.65, .85, .7, 1.95, 1.1)),
    Trial("neighbors-residual", "Соседи · история и локальный прогноз", (*HISTORY, "mode-contacts"),
          (.65, .85, .7, 1.8, .6, .8)),
)


def asset_blocks(shards, destination: Path) -> dict[str, np.ndarray]:
    if destination.is_file():
        with np.load(destination) as cache:
            return {name: cache[name] for name in cache.files}
    announce("Серия 85+ · строю признаки недавней активности и симметричный профиль доноров")
    original = shards.shard("train")
    source = log_contacts(original.contacts)
    repeated = sparse.csr_matrix(source.shape, dtype=np.float32)
    overall = np.zeros_like(original.behavior)
    recent = np.zeros_like(original.behavior)
    for i, window in enumerate(FIT):
        activity = shards.shard(window)
        behavior = normalize(activity.behavior)
        behavior[~activity.evaluable] = 0
        recent += 2 ** ((i + 1 - len(FIT)) / 2) * behavior
        overall += behavior
        counts = activity.contacts
        counts.data[:] = 1.0
        repeated += counts
    already_known = original.contacts
    already_known.data[:] = 1
    unseen = (repeated - repeated.multiply(already_known)).tocsr()
    unseen.eliminate_zeros()
    unseen.data[unseen.data < 2] = 0
    unseen.eliminate_zeros()
    frequency = np.diff(source.tocsc().indptr)
    idf = np.sqrt(np.log1p(shards.n_hosts / np.maximum(frequency, 1))).astype(np.float32)
    source = normalize(source.multiply(idf).tocsr())
    predicted = normalize(log_contacts(unseen).multiply(idf).tocsr())
    dims = min(96, source.shape[0] - 1, source.shape[1] - 1)
    low_rank = TruncatedSVD(n_components=dims, n_iter=5, random_state=11)
    coordinates = low_rank.fit_transform(sparse.vstack((source, predicted), format="csr"))
    donors, queries = np.split(normalize(coordinates), 2)
    basis, projected = np.linalg.qr(np.column_stack((donors, queries)), mode="reduced")
    forward = projected[:, :dims] @ projected[:, dims:].T
    values, axes = np.linalg.eigh((forward + forward.T) / 2)
    positive = values > 1e-6
    symmetry = normalize((basis @ axes[:, positive]) * np.sqrt(values[positive]))
    result = {"recent": normalize(recent), "uniform": normalize(overall),
              "symmetric": symmetry.astype(np.float32)}
    np.savez(destination, **result)
    return result


def ranked_donors(shards, destination: Path) -> np.ndarray:
    """Embed the graph of donors who rank likely new peers highly in their source contacts."""
    if destination.is_file():
        return np.load(destination)
    announce("Серия 85+ · строю граф доноров по рангам новых контактов из дней 03–13")
    observed = shards.shard("train").contacts
    rank_matrix = observed.copy()
    for start, stop in zip(rank_matrix.indptr[:-1], rank_matrix.indptr[1:]):
        counts = rank_matrix.data[start:stop]
        order = np.argsort(-counts, kind="stable")
        ranks = np.empty(len(order), dtype=np.float32)
        ranks[order] = 1.0 / np.arange(1, len(order) + 1, dtype=np.float32)
        counts[:] = ranks
    history = sparse.csr_matrix(observed.shape, dtype=np.float32)
    for age, window in enumerate(reversed(FIT)):
        contacts = shards.shard(window).contacts
        contacts.data[:] = 1.0
        history += contacts * (2 ** (-age / 4))
    seen = observed.copy()
    seen.data[:] = 1.0
    history = (history - history.multiply(seen)).tocsr()
    history.eliminate_zeros()
    frequency = np.diff(observed.tocsc().indptr)
    idf = np.log1p(shards.n_hosts / np.maximum(frequency, 1)).astype(np.float32)
    history = normalize(history.multiply(idf).tocsr())

    profile = rank_matrix.T.tocsr()
    neighbors = min(12, shards.n_hosts - 1)
    rows, cols, weights = [], [], []
    for start in range(0, shards.n_hosts, 256):
        end = min(start + 256, shards.n_hosts)
        affinity = (history[start:end] @ profile).toarray()
        affinity[np.arange(end - start), np.arange(start, end)] = 0
        top = np.argpartition(-affinity, neighbors - 1, axis=1)[:, :neighbors]
        values = np.take_along_axis(affinity, top, axis=1)
        rows.append(np.repeat(np.arange(start, end), neighbors))
        cols.append(top.ravel())
        weights.append(values.ravel())
    adjacency = sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(shards.n_hosts, shards.n_hosts))
    adjacency = normalize(adjacency)
    adjacency = ((adjacency + adjacency.T) * .5).tocsr()
    adjacency.eliminate_zeros()
    dims = min(96, shards.n_hosts - 1)
    axes = TruncatedSVD(n_components=dims, n_iter=7, random_state=17).fit_transform(adjacency)
    result = normalize(axes).astype(np.float32)
    partial = destination.with_suffix(".part")
    with partial.open("wb") as stream:
        np.save(stream, result)
    partial.replace(destination)
    return result


def neighborhood_modes(shards, destination: Path) -> dict[str, np.ndarray]:
    """Use different activity patterns and trust contact history where it repeats out of time."""
    if destination.is_file():
        with np.load(destination) as stored:
            return {name: stored[name] for name in stored.files}
    announce("Соседи · выделяю режимы активности и оцениваю повторяемость на днях 03–13")
    attendance = np.stack([shards.shard(window).evaluable for window in FIT])
    patterns = normalize(attendance.astype(np.float32))
    groups = KMeans(n_clusters=2, n_init=10, random_state=4).fit_predict(patterns)
    baseline = shards.shard("train")
    observed = baseline.contacts
    seen = observed.copy()
    seen.data[:] = 1
    halves = [sparse.csr_matrix(observed.shape, dtype=np.float32) for _ in range(2)]
    profile = [np.zeros_like(baseline.behavior) for _ in range(2)]
    peer_profiles = [sparse.csr_matrix(observed.shape, dtype=np.float32) for _ in range(2)]
    occurrences = np.zeros((2, shards.n_hosts), dtype=np.float32)
    for i, window in enumerate(FIT):
        day = shards.shard(window)
        group = int(groups[i])
        behavior = normalize(day.behavior)
        behavior[~day.evaluable] = 0
        profile[group] += behavior
        occurrences[group] += day.evaluable
        contacts = day.contacts
        peer_profiles[group] += log_contacts(contacts)
        contacts.data[:] = 1
        novel = (contacts - contacts.multiply(seen)).tocsr()
        novel.eliminate_zeros()
        halves[int(i >= len(FIT) // 2)] += novel

    unit_halves = [normalize(half) for half in halves]
    agreement = np.asarray(unit_halves[0].multiply(unit_halves[1]).sum(axis=1)).ravel()
    average = float(np.median(agreement[agreement > 0])) if np.any(agreement > 0) else 1.0
    reliability = np.clip(agreement / max(average, 1e-6), 0, 1.5) / 1.5
    availability = np.sqrt(occurrences / np.maximum(occurrences.sum(axis=0), 1))
    mode_behaviors, mode_contacts = [], []
    for group in range(2):
        weight = availability[group, :, None]
        mode_behaviors.append(normalize(profile[group]) * weight)
        contacts = peer_profiles[group]
        frequency = np.diff(contacts.tocsc().indptr)
        idf = np.sqrt(np.log1p(shards.n_hosts / np.maximum(frequency, 1))).astype(np.float32)
        contacts = normalize(contacts.multiply(idf).tocsr())
        dims = min(48, contacts.shape[0] - 1, contacts.shape[1] - 1)
        projected = TruncatedSVD(n_components=dims, n_iter=6, random_state=19 + group).fit_transform(contacts)
        mode_contacts.append(normalize(projected) * weight)
    result = {"mode-behavior": normalize(np.concatenate(mode_behaviors, axis=1)),
              "mode-contacts": normalize(np.concatenate(mode_contacts, axis=1)) * (.45 + .85 * reliability[:, None])}
    temporary = destination.with_suffix(".part")
    with temporary.open("wb") as stream:
        np.savez(stream, **result)
    temporary.replace(destination)
    return result


def ready_training(work: Path, output: Path, shards, status: Path, state: dict) -> Path:
    from methods.mdtgr.infer import load_checkpoint
    from methods.mdtgr.train import TrainConfig, train

    folder = output / "focused-training"
    checkpoint = folder / "last.pt"
    if (folder / "history.json").is_file():
        return checkpoint
    previous = work / "local" / "tuning" / "fine-tune" / "last.pt"
    backup = work / "local" / "gated-contrastive" / "last.pt"
    model = load_checkpoint(previous if previous.is_file() else backup)
    config = TrainConfig(episodes=list(FIT), epochs=24, anchors=384, architecture="gated_graph",
                         lr=2e-4, tau=.55, weights=(.8, 1.1, 1.0), link_weight=.10,
                         identity_weight=.10, donor_weight=.45)
    state.update(phase="training", epochs=config.epochs, epoch=0)
    save_json(status, state)
    folder.mkdir(exist_ok=True)
    history = []

    def update(record: dict) -> None:
        history.append(record)
        state["epoch"] = record["epoch"]
        save_json(folder / "progress.json", {"epochs": config.epochs, "history": history})
        save_json(status, state)

    announce(f"Серия 85+ · дообучаю GCN, вес доноров 0,45 · {config.epochs} эпох")
    train(shards, config, folder, holdout_start=day_window(14)[0], on_epoch=update,
          initialize=lambda current: current.load_state_dict(model.state_dict()))
    return checkpoint


def local_leader(work: Path) -> dict:
    local = read_json(work / "local" / "status.json")
    tuning = work / "local" / "tuning" / "status.json"
    candidates = [local["best"]]
    if tuning.is_file():
        best = read_json(tuning).get("best")
        if best:
            candidates.append(best)
    return max(candidates, key=lambda row: row["score"])


def run(work: Path, references: Path, output: Path, status: Path, state: dict) -> None:
    import torch
    from methods.mdtgr.dataset import ShardSet
    from methods.mdtgr.infer import load_checkpoint, write_vectors

    torch.set_num_threads(2)
    leader = max([local_leader(work), *state["results"]], key=lambda row: row["score"])
    if leader["score"] >= TARGET:
        state.update(phase="target", best=leader)
        save_json(status, state)
        return
    state["phase"] = "preparing"
    save_json(status, state)
    shards = ShardSet(work / "history" / "shards", cache_size=3)
    tuning = work / "local" / "tuning"
    known = build_history(shards, tuning / "history.npz")
    features = {**known, **asset_blocks(shards, output / "features.npz")}
    checkpoints = {"gcn": work / "local" / "gated-contrastive" / "last.pt",
                   "mlp": work / "local" / "mlp-future" / "last.pt",
                   "donor": tuning / "fine-tune" / "last.pt"}
    models = {}
    windows = ["train", *DEV]
    pools = {window: shards.shard(window).pool() for window in DEV}
    hosts = {window: [shards.hosts[index] for index in pool] for window, pool in pools.items()}

    def blocks(model: str):
        if model not in models:
            if model == "focus":
                checkpoints[model] = ready_training(work, output, shards, status, state)
            models[model] = encode_blocks(shards, load_checkpoint(checkpoints[model]), windows)
        return models[model]

    completed = {row["name"] for row in state["results"]}
    failed = set(state.get("failures", {}))
    for trial in TRIALS:
        if trial.name in completed or trial.name in failed:
            continue
        state.update(phase="scoring", candidate=trial.name)
        save_json(status, state)
        try:
            base = blocks(trial.model)
            mlp = blocks("mlp") if any(name.startswith("mlp-") for name in trial.blocks) else None
            if "ranked" in trial.blocks and "ranked" not in features:
                features["ranked"] = ranked_donors(shards, output / "ranked-donors.npy")
            if any(key.startswith("mode-") for key in trial.blocks) and "mode-behavior" not in features:
                features.update(neighborhood_modes(shards, output / "neighborhood-modes.npz"))
            folder = output / trial.name
            folder.mkdir(exist_ok=True)

            def make_vectors(window: str) -> np.ndarray:
                available = {**features, **dict(zip(GCN, base[window]))}
                if mlp is not None:
                    available["mlp-code"], available["mlp-dynamic"] = mlp[window][1:]
                return vectors_for(tuple(available[name] for name in trial.blocks), trial.weights)

            state["phase"] = "scoring"
            source = folder / "embeddings.csv"
            if not source.is_file():
                write_vectors(source, shards.hosts, make_vectors("train"))
            by_day = {}
            for window, key in DEV.items():
                state["day"] = int(window[-2:])
                save_json(status, state)
                report = folder / f"{window}.json"
                if report.is_file():
                    by_day[window] = read_json(report)
                    continue
                later = write_vectors(folder / f"{window}.csv", hosts[window], make_vectors(window)[pools[window]])
                by_day[window] = evaluate_window(source, later, references / key, references / "validation", key,
                                                 include_diagnostics=False)
                save_json(report, by_day[window])
                announce(f"Серия 85+ · {trial.label} · день {state['day']} · {by_day[window]['score']:.2f}")
            score = sum(report["score"] for report in by_day.values()) / len(by_day)
            result = {"name": trial.name, "label": trial.label, "score": score, "by_day": by_day,
                      "blocks": trial.blocks, "weights": trial.weights, "model": trial.model}
            state["results"].append(result)
            state["best"] = max([leader, *state["results"]], key=lambda row: row["score"])
            announce(f"Серия 85+ · {trial.label} · Score {score:.2f}")
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            state.setdefault("failures", {})[trial.name] = str(exc)
            announce(f"Серия 85+ · {trial.label} · {exc}")
        save_json(status, state)
        if state.get("best", leader)["score"] >= TARGET:
            state["phase"] = "target"
            save_json(status, state)
            return
    state["phase"] = "complete"
    save_json(status, state)


def wait_for(pids: list[int]) -> None:
    for pid in pids:
        while True:
            state = subprocess.run(["/bin/ps", "-p", str(pid), "-o", "state="],
                                   capture_output=True, text=True).stdout.strip()
            if not state or state.startswith("Z"):
                break
            time.sleep(10)


def main() -> None:
    root = DEFAULT_DISK / "PT_PROJECT_ML"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=root / "train85-day90")
    parser.add_argument("--references", type=Path, default=root / "late_test" / "reference")
    parser.add_argument("--wait-for", type=int, nargs="*", default=[])
    args = parser.parse_args()
    output = args.work / "local" / "sweep"
    output.mkdir(parents=True, exist_ok=True)
    status = output / "status.json"
    plans = [{"name": trial.name, "label": trial.label, "epochs": 24 if trial.model == "focus" else None}
             for trial in TRIALS]
    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("серия уже запущена")
        state = read_json(status) if status.is_file() else {
            "phase": "queued", "target": TARGET, "recipes": plans, "results": [], "failures": {}}
        state["recipes"] = plans
        if state["phase"] == "complete" and len(state["results"]) < len(plans):
            state["phase"] = "queued"
        save_json(status, state)
        announce(f"Серия 85+ · {len(plans)} кандидатов в очереди")
        wait_for(args.wait_for)
        with (args.work / "local.lock").open("a") as worker:
            fcntl.flock(worker, fcntl.LOCK_EX)
            with threadpool_limits(limits=2):
                try:
                    run(args.work, args.references, output, status, state)
                except Exception as exc:
                    state.update(phase="error", error=str(exc))
                    save_json(status, state)
                    raise


if __name__ == "__main__":
    main()
