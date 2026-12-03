"""Отпечаток устойчивых контактов для TRACE."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .denoising import normalize
from .static import node_fingerprint

DIMENSION = 128
WEIGHT = 0.5
PRIOR = 20
TRAIN_PAIRS = ((3, 7), (4, 9), (6, 10))


def fit_weights(read_day, n_hosts):
    samples = []
    for source, target in TRAIN_PAIRS:
        first = pd.MultiIndex.from_frame(read_day(source)[["host_id", "partner"]])
        later = pd.MultiIndex.from_frame(read_day(target)[["host_id", "partner"]])
        frame = pd.DataFrame({"partner": first.get_level_values("partner"), "repeated": first.isin(later)})
        samples.append(frame.groupby("partner", sort=False)["repeated"].agg(["size", "sum"]))
    aggregate = pd.concat(samples).groupby(level=0, sort=False).sum()
    occurrences, repeated = aggregate["size"], aggregate["sum"]
    global_rate = repeated.sum() / occurrences.sum()
    if not 0 < global_rate <= 1:
        raise ValueError("Нельзя оценить повторяемость исторических контактов")
    rate = (repeated + PRIOR * global_rate) / (occurrences + PRIOR)
    stability = np.sqrt(rate / global_rate).clip(lower=0.25, upper=3.0)
    mean_degree = occurrences / len(TRAIN_PAIRS)
    rarity = np.log((1 + n_hosts) / (1 + mean_degree)).clip(lower=1, upper=3)
    return (stability * rarity).rename("weight"), float(global_rate)


def read_contacts(path):
    return pd.read_csv(path, dtype={"host_id": str, "partner": str})


def embedding(contacts, hosts, weights):
    rows = hosts.get_indexer(contacts["host_id"])
    if (rows < 0).any():
        raise ValueError("Контакты содержат исходный хост за пределами когорты")
    cols, partners = pd.factorize(contacts["partner"])
    values = np.log1p(contacts["count"].to_numpy(dtype=np.float32))
    values *= weights.reindex(partners, fill_value=1).to_numpy(np.float32)[cols]
    matrix = csr_matrix((values, (rows, cols)), shape=(len(hosts), len(partners)))
    sketches = np.stack([node_fingerprint(partner, dim=DIMENSION) for partner in partners])
    return normalize(matrix @ sketches)
