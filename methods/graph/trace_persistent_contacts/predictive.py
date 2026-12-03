
import os

os.environ["PT_COMPACT"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["OMP_NUM_THREADS"] = "6"

import json
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import denoising as tgd


BASE = tgd.BASE
OUTPUT = BASE / "predictive_graph_v1"


SEED = 42
DIM = 256
HIDDEN = 768
BATCH = 256
EPOCHS = 30
PAIRS_PER_EPOCH = 48



class PredictiveGraph(nn.Module):

    def __init__(self):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Linear(512, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.GELU(),
        )

        self.residual = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN, HIDDEN),
        )

        self.output_layer = nn.Sequential(
            nn.LayerNorm(HIDDEN),
            nn.Linear(HIDDEN, DIM),
        )

        self.predictor = nn.Sequential(
            nn.Linear(DIM, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
        )

        self.decoder = nn.Sequential(
            nn.Linear(DIM, 512),
            nn.GELU(),
            nn.Linear(512, 512),
        )

    def encode(self, x):
        h = self.input_layer(x)
        h = h + self.residual(h)

        return F.normalize(
            self.output_layer(h),
            dim=1,
        )

    def forward(self, x):
        z = self.encode(x)

        prediction = F.normalize(
            self.predictor(z),
            dim=1,
        )

        reconstruction = F.normalize(
            self.decoder(z),
            dim=1,
        )

        return z, prediction, reconstruction


def cosine_loss(a, b):
    return (
        1.0
        - F.cosine_similarity(a, b, dim=1)
    ).mean()


def compute_loss(model, a, b):
    za, pred, rec = model(a)
    zb = model.encode(b)

    prediction = cosine_loss(pred, b)
    reconstruction = cosine_loss(rec, a)
    temporal = cosine_loss(za, zb)

    logits = za @ zb.T / 0.1

    labels = torch.arange(
        len(a),
        device=a.device,
    )

    contrast = 0.5 * (
        F.cross_entropy(logits, labels)
        + F.cross_entropy(logits.T, labels)
    )

    loss = (
        5.0 * prediction
        + 2.0 * reconstruction
        + 2.0 * temporal
        + contrast
    )

    return loss, {
        "prediction": prediction.item(),
        "reconstruction": reconstruction.item(),
        "temporal": temporal.item(),
        "contrast": contrast.item(),
    }


def make_pairs():
    short = []
    long = []

    for i in range(44):
        for j in range(i + 1, 44):

            day_i = i // 4
            day_j = j // 4

            if day_i == day_j:
                short.append((i, j))

            elif 1 <= day_j - day_i <= 3:
                long.append((i, j))

    return short, long


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    history,
    hosts,
):
    path = OUTPUT / "model.pt"
    temporary = OUTPUT / "model.tmp"

    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "history": history,
            "hosts": hosts.tolist(),
            "dim": DIM,
            "hidden": HIDDEN,
            "seed": SEED,
        },
        temporary,
    )

    temporary.replace(path)

    pd.DataFrame(history).to_csv(
        OUTPUT / "training_history.csv",
        index=False,
    )


def train(x, active, hosts):
    rng = np.random.default_rng(SEED)

    model = PredictiveGraph()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=EPOCHS,
            eta_min=1e-5,
        )
    )

    short, long = make_pairs()

    print(f"Short pairs: {len(short)}")
    print(f"Long pairs: {len(long)}")

    history = []

    for epoch in range(1, EPOCHS + 1):
        started = time.perf_counter()

        model.train()

        n_short = PAIRS_PER_EPOCH // 3
        n_long = PAIRS_PER_EPOCH - n_short

        short_indices = rng.choice(
            len(short),
            size=n_short,
            replace=False,
        )

        long_indices = rng.choice(
            len(long),
            size=n_long,
            replace=False,
        )

        pairs = (
            [short[i] for i in short_indices]
            + [long[i] for i in long_indices]
        )

        rng.shuffle(pairs)

        totals = {
            "loss": 0.0,
            "prediction": 0.0,
            "reconstruction": 0.0,
            "temporal": 0.0,
            "contrast": 0.0,
        }

        batches = 0

        for i, j in pairs:
            valid = np.flatnonzero(
                active[i] & active[j]
            )

            rng.shuffle(valid)

            for start in range(
                0, len(valid), BATCH
            ):
                ids = valid[start:start + BATCH]

                if len(ids) < 2:
                    continue

                a = torch.from_numpy(
                    x[i, ids]
                ).float()

                b = torch.from_numpy(
                    x[j, ids]
                ).float()

                optimizer.zero_grad(
                    set_to_none=True
                )

                loss, parts = compute_loss(
                    model, a, b
                )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite training loss"
                    )

                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    5.0,
                )

                optimizer.step()

                totals["loss"] += loss.item()

                for key, value in parts.items():
                    totals[key] += value

                batches += 1

        if batches == 0:
            raise RuntimeError(
                "No training batches"
            )

        scheduler.step()

        row = {
            "epoch": epoch,
            **{
                key: value / batches
                for key, value in totals.items()
            },
            "seconds": (
                time.perf_counter() - started
            ),
            "batches": batches,
        }

        history.append(row)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"loss={row['loss']:.4f} | "
            f"pred={row['prediction']:.4f} | "
            f"rec={row['reconstruction']:.4f} | "
            f"temp={row['temporal']:.4f} | "
            f"contrast={row['contrast']:.4f} | "
            f"{row['seconds']:.1f}s",
            flush=True,
        )

        if epoch % 5 == 0 or epoch == EPOCHS:
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                history,
                hosts,
            )

    return model


@torch.no_grad()
def encode(model, graph):
    model.eval()

    chunks = []

    for start in range(
        0, len(graph), 512
    ):
        x = torch.from_numpy(
            graph[start:start + 512]
        ).float()

        chunks.append(
            model.encode(x).cpu().numpy()
        )

    return tgd.normalize(
        np.concatenate(chunks, axis=0)
    )



def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(6)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "model.pt").exists():
        raise FileExistsError("Для обучения укажите новый PT_TRACE_WORK")
    x, active, hosts = tgd.load_history()
    train(x, active, hosts)


if __name__ == "__main__":
    main()
