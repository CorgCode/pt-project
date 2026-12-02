"""The real checkpoint smoke test is opt-in; contract tests need no large artifact."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from deploy.inference.codebook import Codebook


def test_codebook_requires_full_flows_and_known_hosts():
    model = Codebook.__new__(Codebook)
    model.hosts = ["a", "b", "c"]
    with pytest.raises(ValueError, match="Full NetFlow"):
        model.preprocess("src,dst,bytes\na,b,10\nb,c,20")
    with pytest.raises(ValueError, match="source cohort"):
        model.preprocess("src,dst,bytes\na,unknown,10\nb,c,20")
    with pytest.raises(ValueError, match="flow records"):
        model.preprocess("host_id,emb_0\na,1\nb,2")


def test_codebook_rejects_a_substitute_checkpoint_before_loading(tmp_path):
    checkpoint = tmp_path / "model.pkl"
    checkpoint.write_bytes(b"not the published checkpoint")
    with pytest.raises(ValueError, match="published SHA-256"):
        Codebook(checkpoint, "multiday-codebook-v1")


@pytest.mark.skipif(not os.getenv("PT_CODEBOOK_REAL_CHECKPOINT"), reason="requires the 1.2 GB frozen checkpoint")
def test_real_leader_service(tmp_path, monkeypatch):
    import pandas as pd
    from fastapi.testclient import TestClient
    from deploy.inference.service import app
    from pipeline.data import ProcessedData

    checkpoint = Path(os.environ["PT_CODEBOOK_REAL_CHECKPOINT"]).resolve()
    os.link(checkpoint, tmp_path / "model.pkl")
    import subprocess
    from deploy.inference.codebook_runtime import FROZEN_CODE_COMMIT
    with (tmp_path / "model_code.tar").open("wb") as stream:
        subprocess.run(["git", "archive", FROZEN_CODE_COMMIT, "experiments/multiday", "experiments/overnight"], stdout=stream, check=True)
    files = {}
    for name in ("model.pkl", "model_code.tar"):
        with (tmp_path / name).open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {"version": "multiday-codebook-v1", "files": files}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("PT_MODEL_VERSION", manifest["version"])
    monkeypatch.delenv("PT_MODEL_ADAPTER", raising=False)
    monkeypatch.setenv("PT_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("PT_MODEL_MANIFEST_SHA256", hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest())
    data = ProcessedData(Path(os.getenv("PT_CODEBOOK_REAL_DATA", "data/late_benchmark/processed")))
    cohort = set(data.cohort)
    sample = pd.read_csv(data.root / "flows/test_day90.csv", nrows=10000,
                         dtype={"src": str, "dst": str, "proto": str, "dst_port": str})
    sample = sample[sample.src.isin(cohort) & sample.dst.isin(cohort) & (sample.src != sample.dst)].head(100)
    csv = sample.to_csv(index=False)
    with TestClient(app) as client:
        assert client.get("/ready").json()["version"] == "multiday-codebook-v1"
        first = client.post("/v1/predict", json={"csv": csv})
        assert first.status_code == 200, first.text[:300]
        result = first.json()
        assert result["provenance"]["method"] == "multiday_codebook"
        assert result["stats"]["dimensions"] == 896
        assert len(result["dataset"]) >= 3
        assert result == client.post("/v1/predict", json={"csv": csv}).json()
        changed = client.post("/v1/predict", json={"csv": sample.iloc[:-1].to_csv(index=False)})
        assert changed.status_code == 200, changed.text[:300]
        assert changed.json()["provenance"]["input_sha256"] != result["provenance"]["input_sha256"]
        assert result == client.post("/v1/predict", json={"csv": csv}).json()
        assert client.post("/v1/predict", json={"csv": "src,dst\na,b\nb,c"}).status_code == 422
        if os.getenv("PT_CODEBOOK_SMOKE_OUT"):
            Path(os.environ["PT_CODEBOOK_SMOKE_OUT"]).write_text(json.dumps({"csv": csv, "result": result}))
        # Explain the actual encoder's nearest pair through the asynchronous API.
        import numpy as np
        from time import monotonic, sleep
        from app.operator.explanations import validate_explanation
        from deploy.inference.adapter import csv_digest
        rows = result["dataset"]
        anchor = rows[0]
        neighbor = max((row for row in rows if row["id"] != anchor["id"]),
                       key=lambda row: np.dot(anchor["v"], row["v"]) / (anchor["norm"] * row["norm"]))
        started = client.post("/v1/explanations", json={"csv": csv, "a": anchor["id"], "b": neighbor["id"]})
        assert started.status_code == 202
        deadline = monotonic() + 120
        while monotonic() < deadline:
            explanation = client.get("/v1/explanations/" + started.json()["id"]).json()
            if explanation["status"] != "running":
                break
            sleep(.025)
        assert explanation["status"] == "complete", explanation
        validate_explanation(explanation["result"], {"digest": csv_digest(csv), "a": anchor["id"], "b": neighbor["id"]})
        assert explanation["result"]["model"]["method"] == "multiday_codebook"
