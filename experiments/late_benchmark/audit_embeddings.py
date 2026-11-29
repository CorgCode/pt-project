"""Audit every published host matrix and round-trip the leader through SQL JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from sqlalchemy import insert

from app.operator.database import connect_database, metadata, users
from app.operator.resources import embedding_result, finish_job, start_job
from deploy.inference.adapter import ADAPTER_API
from evaluation.io import load_embeddings
from hostquery.schema import SCHEMA, envelope
from pipeline.data import ProcessedData
from pipeline.prepare import _sha256


def audit_matrix(path, expected_hosts, dimension, expected_sha256):
    if _sha256(path) != expected_sha256:
        raise ValueError(f"{path}: checksum mismatch")
    frame = load_embeddings(path)
    if list(frame.columns) != [f"emb_{i}" for i in range(dimension)]:
        raise ValueError(f"{path}: incorrect coordinate order or dimension")
    if list(frame.index) != expected_hosts:
        raise ValueError(f"{path}: host IDs or row order differ from frozen cohort")
    values = frame.to_numpy(dtype=float)
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError(f"{path}: invalid L2 norm")
    return frame, {"hosts": len(frame), "dimensions": dimension, "sha256": expected_sha256,
                   "min_l2_norm": float(norms.min()), "max_l2_norm": float(norms.max())}


def sql_roundtrip(frame):
    """Every leader row, in bounded chunks; equality checks all float64 coordinates."""
    with tempfile.TemporaryDirectory(prefix="pt-vector-audit-") as directory:
        engine = connect_database(f"sqlite:///{directory}/vectors.sqlite")
        metadata.create_all(engine)
        with engine.begin() as db:
            db.execute(insert(users).values(id="audit", name="audit", salt=b"salt", verifier=b"hash"))
        for start in range(0, len(frame), 200):
            chunk = frame.iloc[start:start + 200]
            values = chunk.to_numpy(dtype=float)
            source = {"schema": SCHEMA, "input_sha256": "0" * 64, "adapter_api": ADAPTER_API,
                      "source": "csv", "synthetic": False, "artifact_manifest_sha256": None,
                      "method": "multiday_codebook", "model_version": "multiday-codebook-v1",
                      "hosts": len(chunk), "dimensions": frame.shape[1]}
            items = [{"id": host, "v": vector.tolist(), "norm": float(np.linalg.norm(vector))}
                     for host, vector in zip(chunk.index, values, strict=True)]
            payload = envelope("dataset", provenance=source, dataset=items, kind="vectors",
                               query={"method": source["method"]},
                               stats={"hosts": len(chunk), "dimensions": frame.shape[1]})
            job = start_job(engine, "audit")
            finish_job(engine, job, "succeeded", payload)
            restored = embedding_result(engine, "audit", job)
            if restored != payload or embedding_result(engine, "another-owner", job) is not None:
                raise ValueError("SQL storage round-trip or ownership mismatch")
            if not np.array_equal(values, np.asarray([row["v"] for row in restored["dataset"]])):
                raise ValueError("SQL storage changed embedding coordinates")
        engine.dispose()
    return {"backend": "SQLite via SQLAlchemy JSON", "rows": len(frame), "coordinates_exact": True,
            "owner_isolation": True, "checksum_verified_on_read": True}


def run(work, processed, benchmark):
    data = ProcessedData(processed)
    record = json.loads(benchmark.read_text())
    report = {"benchmark_id": record["benchmark_id"], "benchmark_sha256": _sha256(benchmark),
              "models": {}, "checks": [
        "sha256", "unique_nonempty_host_ids", "frozen_cohort_and_row_order", "coordinate_order",
        "dimensions", "finite_coordinates", "positive_finite_l2_norms"]}
    leader = None
    for method, status in sorted(record["model_status"].items()):
        if status["status"] != "trained":
            continue
        folder = work / "models" / method
        training = json.loads((folder / "training.json").read_text())
        if training != status["training"]:
            raise ValueError(f"{method}: published training provenance mismatch")
        windows = {}
        for window in ["train", *data.test_windows]:
            path = folder / ("embeddings.csv" if window == "train" else f"{window}.csv")
            digest = training["source_sha256"] if window == "train" else json.loads(path.with_suffix(".json").read_text())["sha256"]
            frame, windows[window] = audit_matrix(path, data.evaluable(window), training["dim"], digest)
            if method == "multiday_codebook" and window == "train":
                leader = frame
        report["models"][method] = windows
        print(f"audited {method}: source and all three late windows", flush=True)
    if leader is None:
        raise ValueError("The leader is absent")
    report["sql_roundtrip"] = sql_roundtrip(leader)
    report["model_count"] = len(report["models"])
    report["matrix_count"] = sum(map(len, report["models"].values()))
    report["host_vector_rows"] = sum(window["hosts"] for windows in report["models"].values() for window in windows.values())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--work", type=Path, default=Path("runs/late_benchmark"))
    parser.add_argument("--processed", type=Path, default=Path("data/late_benchmark/processed"))
    parser.add_argument("--benchmark", type=Path, default=Path("scoreboard/benchmark.json"))
    parser.add_argument("--out", type=Path, default=Path("scoreboard/embedding_audit.json"))
    args = parser.parse_args()
    report = run(args.work, args.processed, args.benchmark)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Passed: {report['matrix_count']} matrices, {report['host_vector_rows']} host vectors", flush=True)
