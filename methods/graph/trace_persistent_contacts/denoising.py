"""Временная проекция статического графа."""

import os
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

BASE = Path(os.environ.get("PT_TRACE_WORK", "runs/trace_persistent_contacts"))
CACHE = BASE / "features"
DIM = 128
REGULARIZATION = 1.0

def normalize(x):
    x = np.asarray(x, dtype=np.float32)

    return x / np.maximum(
        np.linalg.norm(
            x, axis=1, keepdims=True
        ),
        1e-8,
    )


def load_history():
    xs = []
    masks = []
    hosts = None

    for day in range(2, 13):
        path = CACHE / f"day{day:02d}_10_14_1h.npz"

        print(f"Loading {path.name}", flush=True)

        with np.load(path, allow_pickle=True) as d:
            current_hosts = d["hosts"].astype(str)

            if hosts is None:
                hosts = current_hosts
            else:
                assert np.array_equal(
                    hosts, current_hosts
                )

            x = d["static"].astype(np.float32)
            active = d["active"].astype(bool)

            assert x.shape == (
                4, len(hosts), 512
            )

            assert active.shape == x.shape[:2]
            assert np.isfinite(x).all()

            xs.append(x)
            masks.append(active)

    return (
        np.concatenate(xs, axis=0),
        np.concatenate(masks, axis=0),
        hosts,
    )


def fit_projection(x, active):
    print("\nFitting temporal projection", flush=True)

    counts = active.sum(axis=0)
    eligible = counts >= 2

    sums = np.zeros(
        x.shape[1:], dtype=np.float64
    )

    for window, mask in zip(x, active):
        sums[mask] += window[mask]

    means = sums / np.maximum(
        counts[:, None], 1
    )

    stable = means[eligible]

    center = stable.mean(axis=0)
    centered = stable - center

    sb = (
        centered.T @ centered
        / max(len(stable) - 1, 1)
    )

    sw = np.zeros_like(sb)
    observations = 0

    for window, mask in zip(x, active):
        valid = mask & eligible

        residual = (
            window[valid].astype(np.float64)
            - means[valid]
        )

        sw += residual.T @ residual
        observations += len(residual)

    sw /= max(observations, 1)

    alpha = REGULARIZATION * max(
        np.trace(sw) / sw.shape[0],
        1e-8,
    )

    denominator = (
        sw + alpha * np.eye(sw.shape[0])
    )

    eigenvalues, vectors = eigh(
        sb,
        denominator,
        check_finite=True,
    )

    order = np.argsort(eigenvalues)[::-1][:DIM]

    eigenvalues = eigenvalues[order]
    projection = vectors[:, order]

    # Equalize the Euclidean length of
    # projection directions.
    projection /= np.maximum(
        np.linalg.norm(
            projection,
            axis=0,
            keepdims=True,
        ),
        1e-12,
    )

    print(f"Eligible hosts: {eligible.sum()}")
    print(f"Observations: {observations}")
    print(f"Regularization: {alpha:.8f}")
    print(f"Projection: {projection.shape}")
    print(
        "Eigenvalue range:",
        float(eigenvalues.min()),
        float(eigenvalues.max()),
    )

    return (
        center.astype(np.float32),
        projection.astype(np.float32),
        eigenvalues,
    )
