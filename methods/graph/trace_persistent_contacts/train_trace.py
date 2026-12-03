"""Multiday TRACE training on hourly windows."""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["OMP_NUM_THREADS"] = "6"

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler


from .trace import TraceEncoder

FEATURE_DIR = Path(os.environ.get("PT_TRACE_WORK", "runs/trace_persistent_contacts")) / "features"
MODEL_DIR = Path(os.environ.get("PT_TRACE_WORK", "runs/trace_persistent_contacts")) / "models"

SEED = 42
DIM = 256
BATCH_SIZE = 256


class MultidayTRACE(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = TraceEncoder()

        self.decoder = nn.Sequential(
            nn.Linear(DIM, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 382),
        )

    def forward(self, x):
        z = self.encoder(x)
        reconstruction = self.decoder(z)

        return z, reconstruction


def variance_loss(z):
    scaled = z * np.sqrt(DIM)

    std = torch.sqrt(
        scaled.var(dim=0, unbiased=False)
        + 1e-4
    )

    return F.relu(1 - std).mean()


def covariance_loss(z):
    scaled = z * np.sqrt(DIM)

    centered = scaled - scaled.mean(dim=0)

    cov = (
        centered.T @ centered
        / max(len(z) - 1, 1)
    )

    diagonal = torch.diagonal(cov)

    return (
        cov.square().sum()
        - diagonal.square().sum()
    ) / DIM


def geometry_loss(z, target):
    z = F.normalize(z, dim=1)

    with torch.no_grad():
        target = F.normalize(target, dim=1)
        expected = target @ target.T

    predicted = z @ z.T

    error = (predicted - expected).square()

    return (
        error.sum()
        - torch.diagonal(error).sum()
    ) / (len(z) * (len(z) - 1))


def reconstruction_loss(predicted, target):
    blocks = (
        (0, 242),
        (242, 342),
        (342, 382),
    )

    return sum(
        F.smooth_l1_loss(
            predicted[:, a:b],
            target[:, a:b],
        )
        for a, b in blocks
    ) / len(blocks)


def compute_loss(
    model,
    x1,
    x2,
    behavior1,
    behavior2,
    behavior_weight,
):
    z1, r1 = model(x1)
    z2, r2 = model(x2)

    temporal = (
        1 - (z1 * z2).sum(dim=1)
    ).mean()

    variance = 0.5 * (
        variance_loss(z1)
        + variance_loss(z2)
    )

    covariance = 0.5 * (
        covariance_loss(z1)
        + covariance_loss(z2)
    )

    reconstruction = 0.5 * (
        reconstruction_loss(r1, x1)
        + reconstruction_loss(r2, x2)
    )

    behavior = 0.5 * (
        geometry_loss(z1, behavior1)
        + geometry_loss(z2, behavior2)
    )

    loss = (
        10.0 * temporal
        + 10.0 * variance
        + covariance
        + 2.0 * reconstruction
        + behavior_weight * behavior
    )

    components = {
        "temporal": temporal.item(),
        "variance": variance.item(),
        "covariance": covariance.item(),
        "reconstruction": reconstruction.item(),
        "behavior": behavior.item(),
    }

    return loss, components


def load_training_data(first_day, last_day):
    features = []
    behaviors = []
    active = []
    days = []
    hosts = None

    for day in range(first_day, last_day + 1):

        path = FEATURE_DIR / (
            f"day{day:02d}_10_14_1h.npz"
        )

        with np.load(path) as data:

            current_hosts = data["hosts"]

            if hosts is None:
                hosts = current_hosts
            else:
                assert np.array_equal(
                    hosts, current_hosts
                )

            x = data["features"]
            b = data["behavior"]
            a = data["active"]

            assert x.shape == (4, len(hosts), 382)
            assert a.shape == x.shape[:2]
            assert b.shape[:2] == x.shape[:2]

            assert np.isfinite(x).all()
            assert np.isfinite(b).all()

            features.append(x)
            behaviors.append(b)
            active.append(a.astype(bool))

            days.extend([day] * len(x))

        print("Loaded:", path.name, flush=True)

    return (
        np.concatenate(features),
        np.concatenate(behaviors),
        np.concatenate(active),
        np.asarray(days),
        hosts,
    )


def sample_pairs(days, count, rng):
    pairs = list(
        itertools.combinations(
            range(len(days)), 2
        )
    )

    intra = [
        p for p in pairs
        if days[p[0]] == days[p[1]]
    ]

    inter = [
        p for p in pairs
        if days[p[0]] != days[p[1]]
    ]

    count = min(count, len(pairs))

    n_intra = min(len(intra), count // 4)

    n_inter = min(
        len(inter), count - n_intra
    )

    n_intra = min(
        len(intra), count - n_inter
    )

    selected = []

    for pool, n in (
        (intra, n_intra),
        (inter, n_inter),
    ):
        if n:
            indices = rng.choice(
                len(pool),
                size=n,
                replace=False,
            )

            selected.extend(
                pool[i] for i in indices
            )

    rng.shuffle(selected)

    return selected


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    history,
    epoch,
    args,
    rng,
    hosts,
):
    temporary = path.with_suffix(".tmp.pt")

    torch.save(
        {
            "encoder": model.encoder.state_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler_mean": torch.tensor(
                scaler.mean_,
                dtype=torch.float32,
            ),
            "scaler_scale": torch.tensor(
                scaler.scale_,
                dtype=torch.float32,
            ),
            "hosts": hosts.tolist(),
            "history": history,
            "epoch": epoch,
            "config": vars(args),
            "rng_state": rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
        },
        temporary,
    )

    temporary.replace(path)

    print("Checkpoint:", path, flush=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--first-day", type=int, default=2
    )

    parser.add_argument(
        "--last-day", type=int, default=3
    )

    parser.add_argument(
        "--epochs", type=int, default=10
    )

    parser.add_argument(
        "--pairs-per-epoch",
        type=int,
        default=28,
    )

    parser.add_argument(
        "--behavior-weight",
        type=float,
        default=10.0,
    )

    parser.add_argument(
        "--name",
        default="pilot",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    if not (
        2 <= args.first_day
        <= args.last_day <= 12
    ):
        raise ValueError("Invalid training days")

    if args.epochs < 1:
        raise ValueError("Invalid epoch count")

    if args.pairs_per_epoch < 1:
        raise ValueError("Invalid pair count")

    if (
        not np.isfinite(args.behavior_weight)
        or args.behavior_weight < 0
    ):
        raise ValueError("Invalid behavior weight")

    torch.set_num_threads(6)
    torch.manual_seed(SEED)

    rng = np.random.default_rng(SEED)

    MODEL_DIR.mkdir(
        parents=True, exist_ok=True
    )

    path = MODEL_DIR / f"{args.name}.pt"

    if path.exists() and not args.resume:
        raise FileExistsError(
            f"{path} already exists. "
            "Use --resume or another --name."
        )

    x, behavior, active, days, hosts = (
        load_training_data(
            args.first_day,
            args.last_day,
        )
    )

    scaler = StandardScaler()
    scaler.fit(x[active])

    x = np.clip(
        (x - scaler.mean_) / scaler.scale_,
        -8,
        8,
    ).astype(np.float32)

    x = torch.from_numpy(x)

    behavior = torch.from_numpy(
        behavior.astype(np.float32)
    )

    model = MultidayTRACE()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=1e-5,
        )
    )

    history = []
    start_epoch = 0

    if args.resume:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        for key in (
            "first_day",
            "last_day",
            "epochs",
            "pairs_per_epoch",
            "behavior_weight",
        ):
            assert (
                checkpoint["config"][key]
                == getattr(args, key)
            ), f"Resume config mismatch: {key}"

        assert checkpoint["hosts"] == hosts.tolist()

        assert np.allclose(
            checkpoint["scaler_mean"].numpy(),
            scaler.mean_,
        )

        assert np.allclose(
            checkpoint["scaler_scale"].numpy(),
            scaler.scale_,
        )

        model.load_state_dict(
            checkpoint["model"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler"]
        )

        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"]

        rng.bit_generator.state = (
            checkpoint["rng_state"]
        )

        torch.set_rng_state(
            checkpoint["torch_rng_state"]
        )

    print("Windows:", len(x), flush=True)
    print("Hosts:", len(hosts), flush=True)
    print("Behavior weight:", args.behavior_weight)
    print("Pairs per epoch:", args.pairs_per_epoch)

    started = time.perf_counter()

    for epoch in range(
        start_epoch, args.epochs
    ):
        epoch_started = time.perf_counter()

        model.train()

        pairs = sample_pairs(
            days,
            args.pairs_per_epoch,
            rng,
        )

        totals = {
            "loss": 0.0,
            "temporal": 0.0,
            "variance": 0.0,
            "covariance": 0.0,
            "reconstruction": 0.0,
            "behavior": 0.0,
        }

        steps = 0

        for a, b in pairs:

            indices = np.flatnonzero(
                active[a] & active[b]
            )

            rng.shuffle(indices)

            for start in range(
                0, len(indices), BATCH_SIZE
            ):
                batch = indices[
                    start:start + BATCH_SIZE
                ]

                if len(batch) < 2:
                    continue

                loss, components = compute_loss(
                    model,
                    x[a, batch],
                    x[b, batch],
                    behavior[a, batch],
                    behavior[b, batch],
                    args.behavior_weight,
                )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite training loss"
                    )

                optimizer.zero_grad(
                    set_to_none=True
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    5.0,
                )

                optimizer.step()

                totals["loss"] += loss.item()

                for key, value in components.items():
                    totals[key] += value

                steps += 1

        if not steps:
            raise RuntimeError("No training batches")

        scheduler.step()

        averages = {
            key: value / steps
            for key, value in totals.items()
        }

        elapsed = (
            time.perf_counter() - epoch_started
        )

        history.append(
            {
                "epoch": epoch + 1,
                "seconds": elapsed,
                **averages,
            }
        )

        print(
            f"Epoch {epoch + 1:03d}/{args.epochs} | "
            f"Loss: {averages['loss']:.4f} | "
            f"Pairs: {len(pairs)} | "
            f"{elapsed:.2f} sec",
            flush=True,
        )

        print(
            " | ".join(
                f"{key}: {value:.4f}"
                for key, value in averages.items()
                if key != "loss"
            ),
            flush=True,
        )

        if (
            (epoch + 1) % 5 == 0
            or epoch + 1 == args.epochs
        ):
            save_checkpoint(
                path,
                model,
                optimizer,
                scheduler,
                scaler,
                history,
                epoch + 1,
                args,
                rng,
                hosts,
            )

    print(
        "Training time:",
        round(time.perf_counter() - started, 2),
        "seconds",
        flush=True,
    )


if __name__ == "__main__":
    main()
