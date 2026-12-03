"""Обучение графовых блоков и экспорт TRACE Persistent Contacts."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("PT_COMPACT", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("OMP_NUM_THREADS", "6")

import numpy as np
import pandas as pd
import torch

from evaluation import scoreboard, submit
from evaluation.evaluate import run
from evaluation.partners import build_partners
from evaluation.validate import validate_submission
from pipeline.data import ProcessedData

from . import denoising as GRAPH, netflow as loader, persistent, predictive
from .static import graph_features
from .trace import TraceEncoder, extract_features

WORK = GRAPH.BASE
PROCESSED = Path(os.environ.get("PT_TRACE_PROCESSED", "runs/lanl_day02/processed"))
TRACE_CHECKPOINT = WORK / "models/full_v1.pt"
TPG_CHECKPOINT = WORK / "predictive_graph_v1/model.pt"
TGD_PROJECTION = WORK / "graph_sweep_v1/projection_reg1.npz"
CONTACT_WEIGHTS = WORK / "persistent_contacts_identity_v1/partner_weights.csv"
METHOD = "trace_persistent_contacts"
VECTOR_DIMENSION, CSV_FORMAT, CSV_MAX_BYTES = 1280, "%.7f", 95_000_000
FILES = {2: "embeddings.csv", 13: "day13.csv", 14: "test.csv",
         15: "test_day15.csv", 16: "test_day16.csv"}
REQUIRED = {"consistency@10_mean", "link_learned_roc_auc", "partner_new_mrr",
            "pair_roc_auc", "identity_top1"}


def encode(model, checkpoint, features):
    mean, scale = checkpoint["scaler_mean"].numpy(), checkpoint["scaler_scale"].numpy()
    inputs = torch.from_numpy(np.clip((features - mean) / scale, -8, 8).astype(np.float32))
    with torch.no_grad():
        vectors = torch.cat([model(x) for x in inputs.split(512)]).numpy()
    return GRAPH.normalize(vectors)


class Exporter:
    def __init__(self):
        self.trace_checkpoint = torch.load(TRACE_CHECKPOINT, map_location="cpu", weights_only=True)
        self.hosts = pd.Index(self.trace_checkpoint["hosts"], name="host_id")
        if not self.hosts.is_unique or len(self.hosts) != 6453:
            raise ValueError("Порядок или состав исходной когорты некорректен")
        tpg_checkpoint = torch.load(TPG_CHECKPOINT, map_location="cpu", weights_only=True)
        if list(self.trace_checkpoint.get("hosts", self.hosts)) != list(self.hosts) or list(tpg_checkpoint["hosts"]) != list(self.hosts):
            raise ValueError("Порядок хостов checkpoint отличается от исходной когорты")
        self.trace = TraceEncoder()
        self.trace.load_state_dict(self.trace_checkpoint["encoder"])
        self.trace.eval()
        self.tpg = predictive.PredictiveGraph()
        self.tpg.load_state_dict(tpg_checkpoint["model"])
        with np.load(TGD_PROJECTION) as projection:
            self.center = projection["center"]
            self.projection = projection["projection"][:, :128]
        self.weights = pd.read_csv(CONTACT_WEIGHTS, dtype={"partner": str}).set_index("partner")["weight"]
        torch.set_num_threads(6)

    def window(self, day, start, end):
        if day == 2:
            data = ProcessedData(PROCESSED)
            if list(data.cohort) != list(self.hosts):
                raise ValueError("Исходная когорта не совпадает с checkpoint")
            flows = data.training_flows()
        else:
            flows = loader.load_window(day, start, end)
        static = GRAPH.normalize(graph_features(flows, self.hosts))
        trace = encode(self.trace, self.trace_checkpoint, extract_features(flows, list(self.hosts), start, end))
        tgd = GRAPH.normalize((static - self.center) @ self.projection)
        tpg = predictive.encode(self.tpg, static)
        core = GRAPH.normalize(np.concatenate([trace, static, 2 * tgd, tpg], axis=1))
        contacts = build_partners(flows, flows.iloc[:0], self.hosts).drop(columns="window")
        stable = persistent.embedding(contacts, self.hosts, self.weights)
        return GRAPH.normalize(np.concatenate([core, persistent.WEIGHT * stable], axis=1))


def verified_csv(path, hosts):
    if path.stat().st_size >= CSV_MAX_BYTES:
        raise ValueError(f"{path.name}: размер превышает локальный лимит упаковки")
    validate_submission(str(path))
    frame = pd.read_csv(path, dtype={"host_id": str}, usecols=["host_id"])
    if not pd.Index(frame["host_id"]).equals(hosts):
        raise ValueError(f"{path.name}: нарушен порядок хостов")


def write_vectors(path, hosts, matrix):
    if matrix.shape != (len(hosts), VECTOR_DIMENSION) or not np.isfinite(matrix).all():
        raise ValueError(f"{path.name}: неверная размерность или неконечные координаты")
    temporary = path.with_suffix(".tmp")
    data = pd.DataFrame(matrix, columns=[f"emb_{i}" for i in range(VECTOR_DIMENSION)], index=hosts)
    data.to_csv(temporary, index_label="host_id", float_format=CSV_FORMAT)
    verified_csv(temporary, hosts)
    temporary.replace(path)


def dev_score(train, later, reference, fit_reference):
    result = run(train, reference, METHOD, n_boot=0, seed=0, fit_reference_dir=fit_reference)
    submit.add_identity(result, train, later, reference, shared=True, n_boot=0)
    columns = {row["metric"]: row["title"] for row in result["summary"] if row["metric"] in REQUIRED}
    if set(columns) != set(REQUIRED):
        raise ValueError("Неполный набор метрик для проверки на Day 13")
    return float(scoreboard.overall_score([result], columns)[METHOD]), result["metrics"]



def fit_graph():
    if TGD_PROJECTION.exists() or CONTACT_WEIGHTS.exists():
        raise FileExistsError("Для обучения укажите новый PT_TRACE_WORK")
    static, active, hosts = GRAPH.load_history()
    center, projection, eigenvalues = GRAPH.fit_projection(static, active)
    del static, active

    def read_day(day):
        start, end = loader.day_bounds(day, 12, 13)
        flows = loader.load_window(day, start, end)
        return build_partners(flows, flows.iloc[:0], hosts)

    weights, _ = persistent.fit_weights(read_day, len(hosts))
    TGD_PROJECTION.parent.mkdir(parents=True, exist_ok=True)
    CONTACT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TGD_PROJECTION, center=center, projection=projection, eigenvalues=eigenvalues)
    weights.to_csv(CONTACT_WEIGHTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fit-graph")
    exporter = commands.add_parser("export")
    exporter.add_argument("--days", nargs="+", type=int, choices=FILES, required=True)
    exporter.add_argument("--out", type=Path, required=True)
    dev = commands.add_parser("check-dev")
    dev.add_argument("--out", type=Path, required=True)
    dev.add_argument("--reference", type=Path, default=WORK / "reference/day13")
    dev.add_argument("--fit-reference", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit-graph":
        fit_graph()
    elif args.command == "export":
        model = Exporter()
        args.out.mkdir(parents=True, exist_ok=True)
        for day in args.days:
            start = (day - 1) * 86400 + (39600 if day == 2 else 45000)
            path = args.out / FILES[day]
            write_vectors(path, model.hosts, model.window(day, start, start + 3600))
            print(path, flush=True)
    else:
        score, _ = dev_score(args.out / FILES[2], args.out / FILES[13], args.reference, args.fit_reference)
        if not np.isfinite(score):
            raise ValueError("Dev Score не определён")
        print(f"Day 13 Dev Score: {score:.6f}")


if __name__ == "__main__":
    main()
