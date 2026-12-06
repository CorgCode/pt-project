"""Train residual neighbor encoders with gradients through the ranking boundary."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from experiments.train85 import DEFAULT_DISK, announce, evaluate_window, read_json, save_json
from experiments.train85_local import DEV, FIT
from methods.mdtgr.dataset import ShardSet, window_tensors
from methods.mdtgr.infer import write_vectors
from methods.mdtgr.losses import partner_listwise_loss
from methods.mdtgr.train import _mask_pair, build_episode

RECIPES = (
    ("linear-rank", "Нейрососеди · линейное преобразование", 14, 0, .30, .035, True),
    ("mlp-rank", "Нейрососеди · MLP и сложные отрицательные пары", 20, 128, .43, .045, True),
    ("mlp-top10", "Нейрососеди · MLP и плавная граница top-10", 22, 128, .45, .028, False),
    ("mlp-conservative", "Нейрососеди · MLP с сохранением геометрии", 18, 96, .23, .04, True),
)


def relaxed_partner_scores(z: torch.Tensor, anchors: torch.Tensor, contacts: torch.Tensor,
                           temperature: float) -> torch.Tensor:
    """Use the same hard top-10 in the forward pass and a smooth gate in the backward pass."""
    similarity = z[anchors] @ z.T
    similarity[torch.arange(len(anchors)), anchors] = -torch.inf
    limit = min(48, z.shape[0] - 1)
    if limit < 1:
        return (z.sum() * 0).expand(len(anchors), contacts.shape[0])
    values, index = similarity.topk(limit, dim=1)
    k = min(10, limit)
    boundary = ((values[:, k - 1] + values[:, min(k, limit - 1)]) * .5).detach()
    soft = values.clamp_min(0) * torch.sigmoid((values - boundary[:, None]) / temperature)
    hard = values.clamp_min(0) * (torch.arange(limit) < k)
    straight_through = hard.detach() + (soft - soft.detach())
    weights = torch.zeros_like(similarity).scatter(1, index, straight_through)
    return torch.sparse.mm(contacts, weights.T).T


def hard_negative_loss(scores: torch.Tensor, positive: torch.Tensor, blocked: torch.Tensor) -> torch.Tensor:
    eligible = positive & ~blocked
    negative = ~positive & ~blocked
    valid = eligible.any(dim=1) & negative.any(dim=1)
    if not bool(valid.any()):
        return scores.sum() * 0
    s = scores[valid].clamp_min(0).log1p()
    best = s.masked_fill(~eligible[valid], -1e4).amax(dim=1)
    hardest = s.masked_fill(~negative[valid], -1e4).topk(min(24, s.size(1)), dim=1).values
    return F.softplus((hardest - best[:, None]) / .6).mean()


def build_model(width: int, hidden: int) -> nn.Module:
    if not hidden:
        return nn.Linear(width, 48, bias=False)
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Linear(hidden, 48))


def embed(base: torch.Tensor, model: nn.Module, gain: float) -> torch.Tensor:
    return F.normalize(torch.cat((base, gain * F.normalize(model(base), dim=1)), dim=1), dim=1)


def load_vectors(shards: ShardSet, path: Path, window: str) -> tuple[list[str], torch.Tensor]:
    frame = pd.read_csv(path, dtype={"host_id": str}).set_index("host_id")
    ids = shards.hosts if window == "train" else shards.eval_hosts(window)
    frame = frame.loc[ids]
    return ids, F.normalize(torch.from_numpy(frame.to_numpy(dtype=np.float32)), dim=1)


def run(work: Path, refs: Path, out: Path, state: dict, status: Path) -> None:
    torch.set_num_threads(2)
    shards = ShardSet(work / "history" / "shards", cache_size=3)
    times = shards.manifest["window_times"]
    if any(times[window][1] > times["test_day14"][0] for window in FIT):
        raise ValueError("Учебное окно пересекает границу оценки")
    source = work / "local" / "sweep" / "history-behavior"
    source_ids, base = load_vectors(shards, source / "embeddings.csv", "train")
    later = {window: load_vectors(shards, source / f"{window}.csv", window) for window in DEV}
    source_tensors = window_tensors(shards.shard("train"))
    episodes = [build_episode(shards, window, link_pairs=0, source_tensors=source_tensors) for window in FIT]
    finished = {row["name"] for row in state["results"]}
    for name, label, epochs, hidden, gain, temperature, hard_loss in RECIPES:
        if name in finished:
            continue
        state.update(phase="training", candidate=name, epoch=0, epochs=epochs)
        save_json(status, state)
        folder = out / name
        folder.mkdir(exist_ok=True)
        torch.manual_seed(19)
        generator = torch.Generator().manual_seed(19)
        model = build_model(base.shape[1], hidden)
        checkpoint = folder / "model.pt"
        if checkpoint.is_file():
            model.load_state_dict(torch.load(checkpoint, weights_only=True))
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-3)
            history = []
            for epoch in range(1, epochs + 1):
                losses = []
                for j in torch.randperm(len(episodes), generator=generator).tolist():
                    episode = episodes[j]
                    embeddings = embed(base, model, gain)[episode.pool_tensor]
                    count = min(192, embeddings.shape[0])
                    anchors = torch.randperm(embeddings.shape[0], generator=generator)[:count]
                    output = relaxed_partner_scores(embeddings, anchors, episode.m_t, temperature)
                    targets, blocked = _mask_pair(episode.m, episode.t_new, anchors, output.shape[1],
                                                  episode.host_col, output.device)
                    loss = partner_listwise_loss(output, targets, blocked, tau=.65)
                    if hard_loss:
                        loss = loss + .28 * hard_negative_loss(output, targets, blocked)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                mean = sum(losses) / len(losses)
                history.append({"epoch": epoch, "loss": mean})
                state["epoch"] = epoch
                save_json(folder / "progress.json", {"epochs": epochs, "history": history})
                save_json(status, state)
                announce(f"{label} · эпоха {epoch}/{epochs} · loss {mean:.4f}")
            pending = checkpoint.with_suffix(".part")
            torch.save(model.state_dict(), pending)
            pending.replace(checkpoint)
        state["phase"] = "scoring"
        save_json(status, state)
        model.eval()
        with torch.no_grad():
            exported = write_vectors(folder / "embeddings.csv", source_ids, embed(base, model, gain).numpy())
        by_day = {}
        for window, key in DEV.items():
            result_file = folder / f"{window}.json"
            if not result_file.is_file():
                ids, data = later[window]
                with torch.no_grad():
                    vectors = write_vectors(folder / f"{window}.csv", ids, embed(data, model, gain).numpy())
                report = evaluate_window(exported, vectors, refs / key, refs / "validation", key,
                                         include_diagnostics=False)
                save_json(result_file, report)
            by_day[window] = read_json(result_file)
            announce(f"{label} · день {window[-2:]} · Score {by_day[window]['score']:.2f}")
        score = sum(result["score"] for result in by_day.values()) / len(by_day)
        state["results"].append({"name": name, "label": label, "epochs": epochs, "score": score,
                                 "by_day": by_day, "checkpoint": str(checkpoint)})
        state["best"] = max(state["results"], key=lambda row: row["score"])
        save_json(status, state)
        announce(f"{label} · средний Score {score:.2f}")
        if score >= 85.0:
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
    args = parser.parse_args()
    out = args.work / "local" / "neural"
    out.mkdir(exist_ok=True)
    status = out / "status.json"
    with (out / "run.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("нейронный подбор уже запущен")
        state = read_json(status) if status.is_file() else {"results": []}
        state.update(phase="queued", recipes=[{"name": name, "label": label, "epochs": epochs}
                                               for name, label, epochs, *_ in RECIPES])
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
