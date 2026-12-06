"""Teach neighbor embeddings from counterfactual changes to the whole donor set."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from experiments.train85 import DEFAULT_DISK, announce, evaluate_window, read_json, save_json
from experiments.train85_local import DEV
from experiments.train85_merge import combine, teacher_targets
from experiments.train85_neural import load_vectors
from methods.mdtgr.dataset import ShardSet
from methods.mdtgr.infer import write_vectors

RECIPES = {
    "swap-preserve": ("Замены соседей · осторожный вес", .27, 15),
    "swap-balanced": ("Замены соседей · баланс", .42, 20),
    "swap-strong": ("Замены соседей · высокий вес", .58, 24),
}


def proposal(contributions: np.ndarray, similarities: np.ndarray, start: np.ndarray,
             desired: np.ndarray) -> list[tuple[int, int, float]]:
    """Replace donors when the combined votes improve the target-versus-distractor margin."""
    selected = start.copy()
    votes = contributions[selected].sum(axis=0)
    rival = ~desired
    swaps = []

    def margin(score):
        return np.log1p(np.maximum(score[..., desired].max(axis=-1), 0)) - np.log1p(
            np.maximum(score[..., rival].max(axis=-1), 0))

    for _ in range(2):
        target_votes = contributions[selected][:, desired].max(axis=1)
        positions = np.argsort(target_votes, kind="stable")[:4]
        remove = selected[positions]
        counterfactual = votes[None, None, :] - contributions[remove, None, :] + contributions[None, :, :]
        gain = margin(counterfactual) - float(margin(votes))
        gain -= .8 * np.maximum(similarities[remove, None] - similarities[None, :], 0)
        gain[:, selected] = -np.inf
        i, j = np.unravel_index(np.argmax(gain), gain.shape)
        improvement = float(gain[i, j])
        if improvement < .07:
            break
        swaps.append((int(j), int(remove[i]), improvement))
        selected[positions[i]] = j
        votes = counterfactual[i, j]
    return swaps


def generate_examples(base: np.ndarray, contacts: sparse.csr_matrix, targets: sparse.csr_matrix,
                      path: Path) -> np.ndarray:
    if path.is_file():
        return np.load(path)
    weighted = contacts.copy()
    weighted.data = np.log1p(weighted.data)
    donor = normalize(weighted).T.tocsr()
    profile = normalize(targets)
    n = len(base)
    examples = []
    for offset in range(0, n, 160):
        stop = min(n, offset + 160)
        rows = np.arange(offset, stop)
        cosine = base[rows] @ base.T
        cosine[np.arange(len(rows)), rows] = -np.inf
        affinity = (profile[rows] @ donor).toarray()
        affinity[np.arange(len(rows)), rows] = 0
        close = min(48, n - 1)
        informative = min(20, n - 1)
        nearest = np.argpartition(-cosine, close - 1, axis=1)[:, :close]
        recommendations = np.argpartition(-affinity, informative - 1, axis=1)[:, :informative]
        for i, row in enumerate(rows):
            forecast = targets.getrow(row)
            if not forecast.nnz:
                continue
            suggestions = recommendations[i][affinity[i, recommendations[i]] > 0]
            pool = np.union1d(nearest[i], suggestions)
            similarities = cosine[i, pool]
            if len(pool) < 11:
                continue
            pool_contacts = contacts[pool].tocsr()
            base_idx = np.argsort(-similarities, kind="stable")[:10]
            raw = pool_contacts[base_idx].multiply(np.maximum(similarities[base_idx], 0)[:, None]).sum(axis=0)
            raw = np.asarray(raw).ravel()
            blocked = contacts.getrow(row).indices
            raw[blocked] = 0
            strongest = np.argpartition(-raw, min(48, len(raw)) - 1)[:48]
            strongest = strongest[raw[strongest] > 0]
            distractions = []
            for edge_start, edge_end in zip(pool_contacts.indptr[:-1], pool_contacts.indptr[1:]):
                values = pool_contacts.data[edge_start:edge_end]
                indices = pool_contacts.indices[edge_start:edge_end]
                if len(values):
                    distractions.extend(indices[np.argsort(-values, kind="stable")[:2]])
            peers = np.unique(np.concatenate([forecast.indices, strongest, distractions]).astype(np.int64))
            peers = np.setdiff1d(peers, blocked)
            desired = np.isin(peers, forecast.indices)
            if not desired.any() or desired.all():
                continue
            contribution = pool_contacts[:, peers].toarray() * np.maximum(similarities, .025)[:, None]
            for add, remove, benefit in proposal(contribution, similarities, base_idx, desired):
                examples.append((row, pool[add], pool[remove], benefit))
        if offset % 960 == 0:
            announce(f"Замены соседей · обучающий граф {stop}/{n} · сравнений {len(examples)}")
    if not examples:
        raise ValueError("Не удалось построить обучающие пары соседей")
    result = np.asarray(examples, dtype=np.float32)
    with path.with_suffix(".part").open("wb") as stream:
        np.save(stream, result)
    path.with_suffix(".part").replace(path)
    return result


def fit_code(base: torch.Tensor, examples: np.ndarray, gain: float, epochs: int, folder: Path,
             status: Path, state: dict) -> torch.Tensor:
    checkpoint = folder / "code.pt"
    if checkpoint.is_file():
        return torch.load(checkpoint, weights_only=True)
    generator = torch.Generator().manual_seed(44)
    code = torch.nn.Parameter(base[:, :64].clone() + torch.randn((len(base), 64), generator=generator) * .015)
    optimizer = torch.optim.AdamW([code], lr=.018, weight_decay=.005)
    indices = torch.from_numpy(examples[:, :3].astype(np.int64))
    importance = torch.from_numpy(examples[:, 3].clip(.1, 2))
    history = []
    for epoch in range(1, epochs + 1):
        losses = []
        for batch in torch.randperm(len(indices), generator=generator).split(768):
            a, p, n = indices[batch].T
            query = combine(base[a], code[a], gain)
            accept = combine(base[p], code[p], gain)
            reject = combine(base[n], code[n], gain)
            good = (query * accept).sum(dim=1)
            bad = (query * reject).sum(dim=1)
            loss = (F.softplus((bad - good + .012) / .04) * importance[batch]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([code], 1)
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append({"epoch": epoch, "loss": sum(losses) / len(losses)})
        state["epoch"] = epoch
        save_json(folder / "progress.json", {"epochs": epochs, "history": history})
        save_json(status, state)
        announce(f"Замены соседей · {state['candidate']} · эпоха {epoch}/{epochs} · loss {history[-1]['loss']:.4f}")
    pending = checkpoint.with_suffix(".part")
    torch.save(code.detach(), pending)
    pending.replace(checkpoint)
    return code.detach()


def run(work: Path, refs: Path, out: Path, status: Path, state: dict) -> None:
    torch.set_num_threads(2)
    shards = ShardSet(work / "history" / "shards", cache_size=2)
    champion = out / "gate-preserve"
    host_ids, base = load_vectors(shards, champion / "embeddings.csv", "train")
    later = {window: load_vectors(shards, champion / f"{window}.csv", window) for window in DEV}
    contacts = sparse.load_npz(out / "source-contacts.npz").tocsr()
    posterior = sparse.load_npz(work / "local" / "forecast" / "posterior.npz").tocsr()
    teacher = teacher_targets(posterior, contacts, 3)
    state["phase"] = "preparing"
    save_json(status, state)
    examples = generate_examples(base.numpy(), contacts, teacher, out / "swap-examples.npy")
    for name, (label, gain, epochs) in RECIPES.items():
        if any(row["name"] == name for row in state["results"]):
            continue
        folder = out / name
        folder.mkdir(exist_ok=True)
        state.update(phase="training", epoch=0, candidate=name)
        save_json(status, state)
        code = fit_code(base, examples, gain, epochs, folder, status, state)
        state["phase"] = "scoring"
        save_json(status, state)
        source = write_vectors(folder / "embeddings.csv", host_ids, combine(base, code, gain).numpy())
        by_day = {}
        for window, key in DEV.items():
            report = folder / f"{window}.json"
            if not report.is_file():
                hosts, features = later[window]
                vectors = write_vectors(folder / f"{window}.csv", hosts,
                                        combine(features, code[shards.shard(window).pool()], gain).numpy())
                save_json(report, evaluate_window(source, vectors, refs / key, refs / "validation", key,
                                                 include_diagnostics=False))
            by_day[window] = read_json(report)
            announce(f"{label} · день {window[-2:]} · Score {by_day[window]['score']:.2f}")
        score = sum(value["score"] for value in by_day.values()) / len(by_day)
        state["results"].append({"name": name, "label": label, "score": score, "epochs": epochs, "by_day": by_day})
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
        state["recipes"] += [{"name": key, "label": label, "epochs": epochs}
                             for key, (label, _, epochs) in RECIPES.items() if key not in known]
        state["phase"] = "queued"
        save_json(status, state)
        with (args.work / "local.lock").open("a") as worker:
            fcntl.flock(worker, fcntl.LOCK_EX)
            with threadpool_limits(limits=2):
                try:
                    run(args.work, args.references, out, status, state)
                except Exception as exc:
                    state.update(phase="error", error=str(exc))
                    save_json(status, state)
                    raise


if __name__ == "__main__":
    main()
