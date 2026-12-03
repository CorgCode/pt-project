
"""TGF — Temporal Graph Fingerprinting."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix

NAME = "temporal_graph_fingerprint"
AUTHOR = "ElliOrNora"

SKETCH_DIM = 256
DIM = SKETCH_DIM * 2
SEED = 42

SHARED_COORDINATES = True

def normalize_rows(x):
    norms = np.linalg.norm(
        x, axis=1, keepdims=True
    )

    return x / np.maximum(norms, 1e-8)

def node_fingerprint(node, dim=SKETCH_DIM):
    """Детерминированный случайный вектор узла."""

    digest = hashlib.blake2b(
        f"{SEED}:{node}".encode("utf-8"),
        digest_size=8,
    ).digest()

    seed = int.from_bytes(digest, "little")

    rng = np.random.default_rng(seed)

    vector = rng.integers(
        0, 2, size=dim
    ).astype(np.float32)

    vector = vector * 2.0 - 1.0

    return vector / np.sqrt(dim)

def neighborhood_fingerprint(
    flows,
    hosts,
    endpoint,
    peer,
):
    """Взвешенный отпечаток соседей хоста."""

    hosts = pd.Index(hosts)

    selected = flows.loc[
        flows[endpoint].isin(hosts),
        [endpoint, peer],
    ]

    edges = (
        selected.groupby(
            [endpoint, peer],
            observed=True,
            sort=False,
        )
        .size()
        .reset_index(name="count")
    )

    if edges.empty:
        return np.zeros(
            (len(hosts), SKETCH_DIM),
            dtype=np.float32,
        )

    peers = pd.Index(
        edges[peer].astype(str).unique()
    )

    rows = hosts.get_indexer(
        edges[endpoint].astype(str)
    )

    cols = peers.get_indexer(
        edges[peer].astype(str)
    )

    weights = np.log1p(
        edges["count"].to_numpy(
            dtype=np.float32
        )
    )

    adjacency = csr_matrix(
        (weights, (rows, cols)),
        shape=(len(hosts), len(peers)),
        dtype=np.float32,
    )

    fingerprints = np.stack([
        node_fingerprint(node)
        for node in peers
    ])

    result = adjacency @ fingerprints

    return normalize_rows(
        result.astype(np.float32)
    )

def graph_features(flows, hosts):
    """Раздельное кодирование направлений графа."""

    outgoing = neighborhood_fingerprint(
        flows, hosts, "src", "dst"
    )

    incoming = neighborhood_fingerprint(
        flows, hosts, "dst", "src"
    )

    combined = np.concatenate(
        [outgoing, incoming],
        axis=1,
    )

    return normalize_rows(combined)
