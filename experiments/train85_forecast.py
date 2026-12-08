"""Learn a direct peer forecast and transfer its scores to the neighbor embeddings."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from evaluation.partners import load_partners
from experiments.train85 import DEFAULT_DISK, announce, evaluate_window, read_json, save_json
from experiments.train85_local import DEV, FIT
from methods.mdtgr.dataset import ShardSet
from methods.mdtgr.infer import write_vectors

RECIPES = (("forecast-light", "Прямой прогноз · малый вес", .45),
           ("forecast-average", "Прямой прогноз · средний вес", .80),
           ("forecast-strong", "Прямой прогноз · высокий вес", 1.25))


def binary(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    result = matrix.copy()
    result.data[:] = 1
    return result


class ForecastHistory:
    """Causal peer features updated only after selecting the next day's training labels."""

    def __init__(self, observed: sparse.csr_matrix) -> None:
        self.observed = binary(observed)
        self.counts = sparse.csr_matrix(observed.shape, dtype=np.float32)
        self.recent = self.counts.copy()
        self.last = self.counts.copy()
        self.frequency = self.counts.copy()
        self.degree = np.asarray(self.observed.sum(axis=0)).ravel()
        self.popularity = self.degree.copy()

    def update(self, contacts: sparse.csr_matrix) -> None:
        self.last = binary(contacts)
        volume = contacts.copy()
        volume.data = np.log1p(volume.data)
        self.counts = self.counts * .82 + volume
        self.recent = self.recent * .45 + self.last
        self.frequency += self.last
        self.popularity = self.popularity * .78 + np.asarray(self.last.sum(axis=0)).ravel()

    def features(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        def lookup(matrix):
            return np.asarray(matrix[rows, cols]).ravel()

        return np.column_stack((lookup(self.counts), lookup(self.recent), lookup(self.last),
                                lookup(self.frequency), np.log1p(self.degree[cols]),
                                np.log1p(self.popularity[cols]))).astype(np.float32)


def fit_forecast(shards: ShardSet, out: Path) -> sparse.csr_matrix:
    cache = out / "posterior.npz"
    if cache.is_file():
        return sparse.load_npz(cache).tocsr()
    rng = np.random.default_rng(23)
    history = ForecastHistory(shards.shard("train").contacts)
    feature_batches, label_batches = [], []
    for index, window in enumerate(FIT):
        later = shards.shard(window)
        actual = binary(later.contacts)
        actual = (actual - actual.multiply(history.observed)).tocsr()
        actual.eliminate_zeros()
        if index >= 3:
            previous = history.frequency.tocoo()
            known = history.observed
            keep = (np.asarray(known[previous.row, previous.col]).ravel() == 0) & later.evaluable[previous.row]
            origins, destinations = previous.row[keep], previous.col[keep]
            if len(origins) > 95_000:
                sample = rng.choice(len(origins), size=95_000, replace=False)
                origins, destinations = origins[sample], destinations[sample]
            active = np.flatnonzero(later.evaluable)
            popular = np.argsort(-history.popularity, kind="stable")[:48]
            cold_rows = rng.choice(active, size=min(15_000, len(origins)), replace=True)
            cold_cols = rng.choice(popular, size=len(cold_rows), replace=True)
            missing = (np.asarray(known[cold_rows, cold_cols]).ravel() == 0) & (
                np.asarray(history.frequency[cold_rows, cold_cols]).ravel() == 0)
            origins = np.concatenate((origins, cold_rows[missing]))
            destinations = np.concatenate((destinations, cold_cols[missing]))
            labels = np.asarray(actual[origins, destinations]).ravel() > 0
            feature_batches.append(history.features(origins, destinations))
            label_batches.append(labels)
            announce(f"Прямой прогноз · учебный {window[-2:]} · пар {len(labels)}")
        history.update(later.contacts)
    features = np.concatenate(feature_batches)
    labels = np.concatenate(label_batches)
    classifier = HistGradientBoostingClassifier(max_iter=75, max_leaf_nodes=20,
                                                min_samples_leaf=100, l2_regularization=1.0,
                                                random_state=23)
    classifier.fit(features, labels)

    observed = history.observed
    prior = np.argsort(-history.popularity, kind="stable")[:48]
    data, rows, cols = [], [], []
    for row in range(shards.n_hosts):
        begin, end = history.frequency.indptr[row:row + 2]
        candidates = np.union1d(history.frequency.indices[begin:end], prior)
        begin, end = observed.indptr[row:row + 2]
        candidates = np.setdiff1d(candidates, observed.indices[begin:end], assume_unique=True)
        if not len(candidates):
            continue
        x = history.features(np.full(len(candidates), row), candidates)
        prediction = classifier.predict_proba(x)[:, 1]
        ranking = np.argsort(-prediction, kind="stable")[:64]
        data.extend(prediction[ranking])
        rows.extend([row] * len(ranking))
        cols.extend(candidates[ranking])
    result = sparse.csr_matrix((np.asarray(data, dtype=np.float32), (rows, cols)), shape=observed.shape)
    sparse.save_npz(cache, result)
    return result


def direct_mrr(shards: ShardSet, posterior: sparse.csr_matrix, reference: Path) -> float:
    """Measure the standalone forecast with the official candidate universe and exclusions."""
    table = load_partners(reference / "partners.csv")
    source = table[table.window == "source"]
    target = table[table.window == "target"]
    universe = set(source.partner)
    contacts = {host: set(group.partner) for host, group in source.groupby("host_id", sort=False)}
    host_index = {host: i for i, host in enumerate(shards.hosts)}
    scores = []
    for host, group in target.groupby("host_id", sort=False):
        if host not in host_index:
            continue
        blocked = contacts.get(host, set()) | {host}
        peers = (set(group.partner) & universe) - blocked
        if not peers:
            continue
        row = posterior.getrow(host_index[host])
        allowed = {shards.partners[i]: float(score) for i, score in zip(row.indices, row.data)
                   if shards.partners[i] in universe and shards.partners[i] not in blocked}
        ranked = np.asarray(list(allowed.values()), dtype=np.float64)
        best = max((allowed.get(peer, 0.0) for peer in peers), default=0.0)
        if best > 0:
            position = 1 + (ranked > best).sum() + ((ranked == best).sum() - 1) / 2
        else:
            remaining = len(universe) - len(universe & blocked) - len(allowed)
            position = 1 + len(allowed) + (max(remaining, 1) - 1) / 2
        scores.append(1 / position)
    if not scores:
        raise ValueError("Нет хостов с новыми собеседниками")
    return float(np.mean(scores))


def donor_embedding(shards: ShardSet, posterior: sparse.csr_matrix) -> np.ndarray:
    source = shards.shard("train").contacts
    for start, end in zip(source.indptr[:-1], source.indptr[1:]):
        source.data[start:end] = 1.0 / rankdata(-source.data[start:end], method="average")
    contacts = source.T.tocsr()
    rows, cols, values = [], [], []
    k = min(12, shards.n_hosts - 1)
    for start in range(0, shards.n_hosts, 192):
        end = min(start + 192, shards.n_hosts)
        relevance = (posterior[start:end] @ contacts).toarray()
        relevance[np.arange(end - start), np.arange(start, end)] = 0
        indices = np.argpartition(-relevance, k - 1, axis=1)[:, :k]
        rows.append(np.repeat(np.arange(start, end), k))
        cols.append(indices.ravel())
        values.append(np.take_along_axis(relevance, indices, axis=1).ravel())
    graph = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(shards.n_hosts, shards.n_hosts))
    graph = normalize(graph)
    symmetric = (graph + graph.T) * .5
    return normalize(TruncatedSVD(n_components=min(96, shards.n_hosts - 1), n_iter=7,
                                  random_state=23).fit_transform(symmetric))


def run(work: Path, refs: Path, out: Path, status: Path, state: dict) -> None:
    from experiments.train85_neural import load_vectors

    shards = ShardSet(work / "history" / "shards", cache_size=2)
    if any(shards.manifest["window_times"][window][1] > shards.manifest["window_times"]["test_day14"][0]
           for window in FIT):
        raise ValueError("Учебные окна пересекаются с датой оценки")
    state["phase"] = "training"
    save_json(status, state)
    forecast = fit_forecast(shards, out)
    state.setdefault("direct", {})
    state["phase"] = "diagnostic"
    save_json(status, state)
    for window, key in DEV.items():
        if window not in state["direct"]:
            state["direct"][window] = direct_mrr(shards, forecast, refs / key)
            save_json(status, state)
            announce(f"Прямой прогноз · день {window[-2:]} · MRR {state['direct'][window]:.4f}")
    signal = donor_embedding(shards, forecast)
    weights = work / "local" / "neural" / "linear-rank"
    source_ids, base = load_vectors(shards, weights / "embeddings.csv", "train")
    later = {window: load_vectors(shards, weights / f"{window}.csv", window) for window in DEV}
    for key, label, weight in RECIPES:
        if any(item["name"] == key for item in state["results"]):
            continue
        folder = out / key
        folder.mkdir(exist_ok=True)
        state.update(phase="scoring", candidate=key)
        save_json(status, state)
        source = write_vectors(folder / "embeddings.csv", source_ids, np.column_stack((base.numpy(), signal * weight)))
        by_day = {}
        for window, name in DEV.items():
            report = folder / f"{window}.json"
            if not report.is_file():
                ids, values = later[window]
                vectors = np.column_stack((values.numpy(), signal[shards.shard(window).pool()] * weight))
                embed = write_vectors(folder / f"{window}.csv", ids, vectors)
                score = evaluate_window(source, embed, refs / name, refs / "validation", name, include_diagnostics=False)
                save_json(report, score)
            by_day[window] = read_json(report)
            announce(f"{label} · день {window[-2:]} · Score {by_day[window]['score']:.2f}")
        score = sum(row["score"] for row in by_day.values()) / len(DEV)
        state["results"].append({"name": key, "label": label, "score": score, "by_day": by_day})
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
    out = args.work / "local" / "forecast"
    out.mkdir(exist_ok=True)
    status = out / "status.json"
    with (out / "run.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("прямой прогноз уже запущен")
        state = read_json(status) if status.is_file() else {"results": []}
        state.update(phase="queued", recipes=[{"name": key, "label": label, "epochs": None}
                                               for key, label, _ in RECIPES])
        save_json(status, state)
        with (args.work / "local.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with threadpool_limits(limits=1):
                try:
                    run(args.work, args.references, out, status, state)
                except Exception as exc:
                    state.update(phase="error", error=str(exc))
                    save_json(status, state)
                    raise


if __name__ == "__main__":
    main()
