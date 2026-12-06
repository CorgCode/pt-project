"""Distill the direct peer forecast into the geometry of the best embeddings."""
from __future__ import annotations

import argparse
import fcntl
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from experiments.train85 import DEFAULT_DISK, TARGET, announce, evaluate_window, read_json, save_json
from experiments.train85_local import DEV, FIT
from experiments.train85_neural import hard_negative_loss, load_vectors, relaxed_partner_scores
from methods.mdtgr.dataset import ShardSet, to_torch_sparse_t
from methods.mdtgr.infer import write_vectors
from methods.mdtgr.losses import partner_listwise_loss, rows_to_mask

RECIPES = (
    ("merge-balanced", "Объединение · малое изменение соседей", 16, .40, .40, 3),
    ("merge-ranked", "Объединение · сильнее прогноз контактов", 20, .65, .60, 2),
    ("merge-conservative", "Объединение · сохранение поведения", 16, .29, .28, 5),
)
FULL_RECIPE = ("merge-full-history", "Объединение · полная история 03–13", 16, .29, .28, 5)


def full_source(shards: ShardSet, source: Path, target: Path, label: str = "день 02") -> sparse.csr_matrix:
    if target.is_file():
        return sparse.load_npz(target).tocsr()
    announce(f"Объединение · читаю полные контакты · {label}")
    host_ids = pd.Index(shards.hosts)
    peer_ids = pd.Index(shards.partners)
    contacts = sparse.csr_matrix((len(host_ids), len(peer_ids)), dtype=np.float32)
    for frame in pd.read_csv(source, usecols=["src", "dst"], dtype=str, chunksize=250_000):
        frame = frame.loc[frame.src != frame.dst]
        for left, right in ((frame.src, frame.dst), (frame.dst, frame.src)):
            row, col = host_ids.get_indexer(left), peer_ids.get_indexer(right)
            good = (row >= 0) & (col >= 0)
            contacts += sparse.csr_matrix((np.ones(good.sum(), dtype=np.float32), (row[good], col[good])),
                                          shape=contacts.shape)
    temporary = target.with_suffix(".part")
    with temporary.open("wb") as stream:
        sparse.save_npz(stream, contacts)
    temporary.replace(target)
    return contacts


def teacher_targets(posterior: sparse.csr_matrix, source: sparse.csr_matrix,
                    limit: int) -> sparse.csr_matrix:
    seen = source.copy()
    seen.data[:] = 1
    targets = (posterior - posterior.multiply(seen)).tocsr()
    targets.eliminate_zeros()
    for start, end in zip(targets.indptr[:-1], targets.indptr[1:]):
        values = targets.data[start:end]
        if len(values) > limit:
            positions = np.argsort(-values, kind="stable")
            values[positions[limit:]] = 0
    targets.eliminate_zeros()
    return targets


def fetch_episodes(shards: ShardSet, contacts: sparse.csr_matrix,
                   teacher: sparse.csr_matrix) -> list[tuple]:
    episodes = []
    own_peer = pd.Index(shards.partners).get_indexer(shards.hosts)
    for window in FIT:
        pool = shards.shard(window).pool()
        if len(pool) < 2:
            continue
        source = contacts[pool].tocsc()
        columns = np.flatnonzero(np.diff(source.indptr))
        source = source[:, columns].tocsr()
        teacher_pool = teacher[pool].tocsc()[:, columns].tocsr()
        own = pd.Index(columns).get_indexer(own_peer[pool])
        donors = source.copy()
        donors.data = np.log1p(donors.data)
        donor_profiles = normalize(donors).T.tocsr()
        episodes.append((torch.from_numpy(pool), source, teacher_pool, own,
                         to_torch_sparse_t(source), donor_profiles))
    return episodes


def donor_loss(vectors: torch.Tensor, anchors: torch.Tensor, teacher: sparse.csr_matrix,
               donor_profiles: sparse.csr_matrix) -> torch.Tensor:
    desired = torch.from_numpy((teacher @ donor_profiles).toarray())
    batch = torch.arange(len(anchors))
    desired[batch, anchors] = 0
    quality, candidates = desired.topk(min(4, vectors.size(0)), dim=1)
    valid = quality[:, 0] > 0
    if not bool(valid.any()):
        return vectors.sum() * 0
    similarity = vectors[anchors] @ vectors.T / .08
    similarity[batch, anchors] = -1e4
    probabilities = similarity[valid].log_softmax(dim=1)
    weights = quality[valid] / quality[valid].sum(dim=1, keepdim=True)
    return -(probabilities.gather(1, candidates[valid]) * weights).sum(dim=1).mean()


def combine(base: torch.Tensor, code: torch.Tensor, gain: float) -> torch.Tensor:
    return F.normalize(torch.cat([base, gain * F.normalize(code, dim=1)], dim=1), dim=1)


def fit_code(base: torch.Tensor, initial: torch.Tensor, episodes: list[tuple], epochs: int,
             gain: float, donor_weight: float, folder: Path, state: dict, status: Path) -> torch.Tensor:
    checkpoint = folder / "code.pt"
    if checkpoint.is_file():
        return torch.load(checkpoint, weights_only=True)
    rng = torch.Generator().manual_seed(53)
    code = nn.Parameter(initial.clone())
    optimizer = torch.optim.AdamW([code], lr=.012, weight_decay=.004)
    history = []
    for epoch in range(1, epochs + 1):
        running = []
        for j in torch.randperm(len(episodes), generator=rng).tolist():
            pool, source, target, own, contact_tensor, profiles = episodes[j]
            active = np.flatnonzero(np.diff(target.indptr))
            if not len(active):
                continue
            rows = active[torch.randperm(len(active), generator=rng)[:192].numpy()]
            anchors = torch.from_numpy(rows)
            vectors = combine(base[pool], code[pool], gain)
            predicted = relaxed_partner_scores(vectors, anchors, contact_tensor, .045)
            positive = rows_to_mask(target, rows, predicted.shape[1])
            blocked = rows_to_mask(source, rows, predicted.shape[1])
            known = own[rows] >= 0
            blocked[torch.from_numpy(np.flatnonzero(known)), torch.from_numpy(own[rows][known])] = True
            positive &= ~blocked
            loss = partner_listwise_loss(predicted, positive, blocked, tau=.60)
            loss = loss + .22 * hard_negative_loss(predicted, positive, blocked)
            loss = loss + donor_weight * donor_loss(vectors, anchors, target[rows], profiles)
            original = base[pool][anchors] @ base[pool].T
            current = vectors[anchors] @ vectors.T
            loss = loss + 2 * (current - original).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([code], 1)
            optimizer.step()
            running.append(float(loss.detach()))
        if not running:
            raise ValueError("В учебных пулах нет кандидатов для прогноза")
        history.append({"epoch": epoch, "loss": sum(running) / len(running)})
        save_json(folder / "progress.json", {"epochs": epochs, "history": history})
        state["epoch"] = epoch
        save_json(status, state)
        announce(f"Объединение · {state['candidate']} · эпоха {epoch}/{epochs} · loss {history[-1]['loss']:.4f}")
    pending = checkpoint.with_suffix(".part")
    torch.save(code.detach(), pending)
    pending.replace(checkpoint)
    return code.detach()


def full_history_forecast(work: Path, out: Path) -> sparse.csr_matrix:
    """Fit the same forecast on all archived learning flows instead of sampled contacts."""
    from experiments.train85_forecast import fit_forecast
    from experiments.train85_history import historical_windows

    shards = ShardSet(work / "history" / "shards", cache_size=1)
    files = historical_windows(work.parent)
    directory = out / "full-teacher"
    directory.mkdir(exist_ok=True)

    class FullHistory:
        n_hosts = shards.n_hosts

        def shard(self, window: str):
            if window not in {"train", *FIT}:
                raise ValueError(f"{window}: окно вне обучения")
            home, key, info = files[window]
            if info["end"] > shards.manifest["window_times"]["test_day14"][0]:
                raise ValueError(f"{window}: окно пересекает границу оценки")
            source = home / "flows" / f"{key}.csv"
            cache = directory / f"{window}.npz"
            label = "день 02" if window == "train" else f"день {window[-2:]}"
            contacts = full_source(shards, source, cache, label)
            return FullContactWindow(contacts, shards.shard(window).evaluable)

    return fit_forecast(FullHistory(), directory)


@dataclass(frozen=True)
class FullContactWindow:
    contacts: sparse.csr_matrix
    evaluable: np.ndarray


def run(work: Path, refs: Path, original: Path, out: Path, status: Path, state: dict,
        *, use_full_history: bool = False) -> None:
    torch.set_num_threads(2)
    shards = ShardSet(work / "history" / "shards", cache_size=2)
    fits = shards.manifest["window_times"]
    if any(fits[window][1] > fits["test_day14"][0] for window in FIT):
        raise ValueError("Учебные окна пересекают начало оценки")
    closest = work / "local" / "neural" / "linear-rank"
    baseline_ids, base = load_vectors(shards, closest / "embeddings.csv", "train")
    originals = {window: load_vectors(shards, closest / f"{window}.csv", window) for window in DEV}
    posterior = (full_history_forecast(work, out) if use_full_history else
                 sparse.load_npz(work / "local" / "forecast" / "posterior.npz").tocsr())
    contacts = full_source(shards, original, out / "source-contacts.npz")
    initial = torch.from_numpy(base.numpy()[:, :48]).clone()
    initial += .02 * torch.randn(initial.shape, generator=torch.Generator().manual_seed(53))
    for key, label, epochs, gain, donor_weight, limit in ((FULL_RECIPE,) if use_full_history else RECIPES):
        if any(row["name"] == key for row in state["results"]):
            continue
        folder = out / key
        folder.mkdir(exist_ok=True)
        state.update(phase="training", candidate=key, epoch=0)
        save_json(status, state)
        targets = teacher_targets(posterior, contacts, limit)
        episodes = fetch_episodes(shards, contacts, targets)
        code = fit_code(base, initial, episodes, epochs, gain, donor_weight, folder, state, status)
        del episodes
        state["phase"] = "scoring"
        save_json(status, state)
        source = write_vectors(folder / "embeddings.csv", baseline_ids, combine(base, code, gain).numpy())
        by_day = {}
        for window, test in DEV.items():
            path = folder / f"{window}.json"
            if not path.is_file():
                names, values = originals[window]
                indices = torch.from_numpy(shards.shard(window).pool())
                vectors = write_vectors(folder / f"{window}.csv", names, combine(values, code[indices], gain).numpy())
                report = evaluate_window(source, vectors, refs / test, refs / "validation", test,
                                         include_diagnostics=False)
                save_json(path, report)
            by_day[window] = read_json(path)
            announce(f"{label} · день {window[-2:]} · Score {by_day[window]['score']:.2f}")
        score = sum(report["score"] for report in by_day.values()) / len(by_day)
        state["results"].append({"name": key, "label": label, "epochs": epochs, "score": score,
                                 "by_day": by_day, "checkpoint": str(folder / "code.pt")})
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
    parser.add_argument("--source", type=Path, default=root / "late_test" / "processed" / "flows" / "train.csv")
    parser.add_argument("--full-history", action="store_true")
    args = parser.parse_args()
    out = args.work / "local" / "merge"
    out.mkdir(exist_ok=True)
    status = out / "status.json"
    with (out / "run.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("объединение уже запущено")
        state = read_json(status) if status.is_file() else {"results": []}
        known = {recipe['name'] for recipe in state.get('recipes', [])}
        state.setdefault("recipes", []).extend({"name": key, "label": label, "epochs": epochs}
                                               for key, label, epochs, *_ in ((FULL_RECIPE,) if args.full_history else RECIPES)
                                               if key not in known)
        state["phase"] = "queued"
        save_json(status, state)
        if args.full_history:
            state.update(phase="preparing", candidate=FULL_RECIPE[0])
            save_json(status, state)
            try:
                with threadpool_limits(limits=1):
                    full_history_forecast(args.work, out)
            except Exception as exc:
                state.update(phase="error", error=str(exc))
                save_json(status, state)
                raise
            state["phase"] = "queued"
            save_json(status, state)
        with (args.work / "local.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with threadpool_limits(limits=2):
                try:
                    state["phase"] = "preparing"
                    save_json(status, state)
                    run(args.work, args.references, args.source, out, status, state,
                        use_full_history=args.full_history)
                except Exception as exc:
                    state.update(phase="error", error=str(exc))
                    save_json(status, state)
                    raise


if __name__ == "__main__":
    main()
