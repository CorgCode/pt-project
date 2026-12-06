"""The original frozen multiday_codebook checkpoint; no refitting or query-ID lookup.

This transductive checkpoint supports its training cohort. CSV endpoints
outside that cohort are rejected rather than assigned invented embeddings.
"""

import io
from math import hypot
from pathlib import Path
import tempfile
import tarfile
import csv as csvlib

import numpy as np
from hostquery.store import dataset_from_csv


class Codebook:
    def __init__(self, checkpoint, version, source_archive=None):
        from deploy.inference.codebook_runtime import load_model, parameters
        self.workspace = tempfile.TemporaryDirectory(prefix="pt-codebook-")
        self.work = Path(self.workspace.name)
        if source_archive is not None:
            with tarfile.open(source_archive) as archive:
                archive.extractall(self.work / "model_code", filter="data")
        self.model = load_model("multiday_codebook", self.work, checkpoint=checkpoint)
        self.hosts = list(self.model.source.index.astype(str))
        self.metadata = {"method": "multiday_codebook", "model_version": version, "dimensions": 896}
        self.metadata["checkpoint_sha256"] = parameters("multiday_codebook")["checkpoint_sha256"]

    def preprocess(self, csv):
        raw = dataset_from_csv(csv)
        if raw.kind != "flows":
            raise ValueError("Expected flow records")
        if set(raw.ids) - set(self.hosts):
            raise ValueError("The frozen model only supports hosts in its source cohort")
        required = {"src", "dst", "ts", "duration", "bytes", "packets", "resp_bytes", "resp_packets", "proto", "dst_port"}
        if not required <= set(next(csvlib.reader(io.StringIO(csv)), [])):
            raise ValueError("Full NetFlow fields required by the trained model")
        import pandas as pd
        flows = pd.read_csv(io.StringIO(csv), dtype={
            name: "string" for name in ("src", "dst", "proto", "src_port", "dst_port")})
        for column in ("src", "dst", "proto", "dst_port"):
            if flows[column].isna().any() or flows[column].str.strip().eq("").any():
                raise ValueError("Missing required NetFlow field")
            flows[column] = flows[column].str.strip()
        for column in required - {"src", "dst", "proto", "dst_port"}:
            flows[column] = pd.to_numeric(flows[column], errors="raise")
            if not np.isfinite(flows[column]).all() or (flows[column] < 0).any():
                raise ValueError("Invalid numeric NetFlow value")
        start = float(flows.ts.min())
        end = max(start + 1, float((flows.ts + flows.duration).max()) + 1)
        return flows, raw.ids, start, end

    def infer(self, prepared):
        from deploy.inference.codebook_runtime import clear_window_cache
        flows, hosts, start, end = prepared
        with tempfile.TemporaryDirectory(dir=self.work) as directory:
            root = Path(directory)
            (root / "flows").mkdir()
            flows.to_csv(root / "flows/test.csv", index=False)
            # Original feature builders use the file identity for their caches.
            class Window:
                cohort = self.hosts
                manifest = {"windows": {"test": {"start": start, "end": end}}}

                def flows(self, window):
                    if window != "test":
                        raise ValueError("Inference cannot access a training window")
                    return flows

            data = Window()
            data.root = root
            clear_window_cache(self.model, root)
            frame = self.model.embed(data, "test", hosts)
            if list(frame.index) != hosts or frame.shape != (len(hosts), 896):
                raise ValueError("Invalid codebook output alignment")
            items = [{"id": host, "v": row, "norm": hypot(*row)}
                     for host, row in zip(hosts, frame.to_numpy(dtype=float).tolist(), strict=True)]
            clear_window_cache(self.model, root)
            return items

    def validate_output(self, prepared, items):
        if [item["id"] for item in items] != prepared[1]:
            raise ValueError("Output hosts do not match input")

    def explain_pair(self, prepared, first, second, progress=None, grouping="protocol"):
        from .pair_explanation import explain_pair
        return explain_pair(self, prepared, first, second, progress=progress, grouping=grouping)


def load(artifacts, version):
    if version != "multiday-codebook-v1" or set(artifacts) != {"model.pkl", "model_code.tar"}:
        raise ValueError("Expected the verified multiday_codebook checkpoint")
    return Codebook(artifacts["model.pkl"], version, artifacts["model_code.tar"])
