"""Blend the forecast and cosine-neighbor votes as a separate new-peer output."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from evaluation.partners import load_partners
from experiments.train85 import DEFAULT_DISK, announce, save_json
from experiments.train85_local import DEV
from methods.mdtgr.dataset import ShardSet

PROFILES = {"neighbors": 0.0, "hybrid-65": .65, "hybrid-82": .82, "hybrid-93": .93, "direct": 1.0}
TARGET_MRR = .30


def fuse_neighbors(votes: dict[int, float], forecast: dict[int, float], weight: float) -> dict[int, float]:
    """Fuse positive evidence over the candidate universe; absent candidates are tied at zero."""
    vote_scale = np.log1p(max(votes.values(), default=0))
    forecast_scale = max(forecast.values(), default=0)
    scores: dict[int, float] = {}
    if vote_scale and weight < 1:
        scores.update((peer, (1 - weight) * float(np.log1p(count) / vote_scale)) for peer, count in votes.items())
    if forecast_scale and weight > 0:
        for peer, probability in forecast.items():
            scores[peer] = scores.get(peer, 0.0) + weight * probability / forecast_scale
    return scores


def rank(scores: dict[int, float], targets: set[int], candidate_count: int) -> tuple[float, float]:
    """Compute reciprocal best rank and Recall@10 with the scoreboard's midrank rule."""
    nonzero = np.asarray(list(scores.values()), dtype=float)
    best = []
    for peer in targets:
        value = scores.get(peer, 0.0)
        if value:
            position = 1 + int((nonzero > value).sum()) + (int((nonzero == value).sum()) - 1) / 2
        else:
            position = 1 + len(nonzero) + (candidate_count - len(nonzero) - 1) / 2
        best.append(position)
    return 1.0 / min(best), sum(position <= 10 for position in best) / len(best)


def measure_day(embeddings: pd.DataFrame, reference: Path, forecast: sparse.csr_matrix,
                roster: list[str], vocabulary: list[str]) -> dict:
    hosts = pd.Index(pd.read_csv(reference / "eval_hosts.csv", dtype=str)["host_id"])
    vectors = embeddings.loc[hosts].to_numpy(dtype=float)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    partners = load_partners(reference / "partners.csv")
    source, future = partners[partners.window == "source"], partners[partners.window == "target"]
    candidates = pd.Index(sorted(source.partner.unique()))
    matrix = sparse.csr_matrix((source["count"].to_numpy(float),
                                (hosts.get_indexer(source.host_id), candidates.get_indexer(source.partner))),
                               shape=(len(hosts), len(candidates)))
    future_ids = candidates.get_indexer(future.partner)
    known = future_ids >= 0
    answer_ids = future.loc[known].assign(peer=future_ids[known]).groupby("host_id")["peer"].agg(set)
    roster_idx = pd.Index(roster).get_indexer(hosts)
    candidate_map = candidates.get_indexer(vocabulary)
    own = candidates.get_indexer(hosts)
    accumulated = {name: [] for name in PROFILES}
    k = min(10, len(hosts) - 1)
    for start in range(0, len(hosts), 96):
        end = min(start + 96, len(hosts))
        rows = np.arange(start, end)
        similarity = vectors[rows] @ vectors.T
        similarity[np.arange(len(rows)), rows] = -np.inf
        closest = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
        values = np.take_along_axis(similarity, closest, axis=1).clip(min=0)
        neighbors = sparse.csr_matrix((values.ravel(), (np.repeat(np.arange(len(rows)), k), closest.ravel())),
                                      shape=(len(rows), len(hosts)))
        counts = (neighbors @ matrix).tocsr()
        for i, row in enumerate(rows):
            exclusion = set(matrix[row].indices)
            if own[row] >= 0:
                exclusion.add(own[row])
            truth = answer_ids.get(hosts[row], set()) - exclusion
            if not truth:
                continue
            neighbor = counts.getrow(i)
            votes = {peer: value for peer, value in zip(neighbor.indices, neighbor.data)
                     if value > 0 and peer not in exclusion}
            prior = forecast.getrow(roster_idx[row])
            direct = {candidate_map[col]: value for col, value in zip(prior.indices, prior.data)
                      if value > 0 and candidate_map[col] >= 0 and candidate_map[col] not in exclusion}
            for label, weight in PROFILES.items():
                scores = fuse_neighbors(votes, direct, weight)
                accumulated[label].append(rank(scores, truth, len(candidates) - len(exclusion)))
    if not accumulated["neighbors"]:
        raise ValueError(f"{reference}: нет оцениваемых новых контактов")
    return {label: {"mrr": float(np.mean(observations, axis=0)[0]),
                    "recall_at_10": float(np.mean(observations, axis=0)[1]),
                    "hosts": len(observations)}
            for label, observations in accumulated.items()}


def main() -> None:
    root = DEFAULT_DISK / "PT_PROJECT_ML"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=root / "train85-day90")
    parser.add_argument("--references", type=Path, default=root / "late_test" / "reference")
    args = parser.parse_args()
    local = args.work / "local"
    roster = ShardSet(args.work / "history" / "shards", cache_size=1)
    posterior = sparse.load_npz(local / "forecast" / "posterior.npz").tocsr()
    vectors = pd.read_csv(local / "neural" / "linear-rank" / "embeddings.csv",
                          dtype={"host_id": str}).set_index("host_id")
    report = {"phase": "scoring", "target": TARGET_MRR, "by_day": {}}
    output = local / "hybrid.json"
    save_json(output, report)
    with threadpool_limits(limits=1):
        for window, key in DEV.items():
            by_profile = measure_day(vectors, args.references / key, posterior, roster.hosts, roster.partners)
            report["by_day"][window] = by_profile
            save_json(output, report)
            announce(f"Гибрид · день {window[-2:]} · " + " · ".join(
                f"{name} MRR={row['mrr']:.4f}" for name, row in by_profile.items()))
    summaries = {}
    for name, weight in PROFILES.items():
        days = [report["by_day"][window][name]["mrr"] for window in DEV]
        summaries[name] = {"forecast_weight": weight, "mrr": sum(days) / len(days), "min_mrr": min(days),
                           "reached": min(days) >= TARGET_MRR}
    hybrids = [name for name in PROFILES if name.startswith("hybrid")]
    selected = max(hybrids, key=lambda name: (summaries[name]["min_mrr"], summaries[name]["mrr"]))
    report.update(phase="complete", summaries=summaries, selected=selected)
    save_json(output, report)
    announce(f"Гибрид · {selected} · средний MRR {summaries[selected]['mrr']:.4f} · минимум {summaries[selected]['min_mrr']:.4f}")


if __name__ == "__main__":
    main()
