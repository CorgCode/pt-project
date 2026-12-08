"""Inference API for a trusted, image-bundled adapter and verified artifacts."""

import asyncio
import hashlib
import hmac
import importlib
import json
import logging
import os
import re
from secrets import token_urlsafe
from time import monotonic
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from deploy.inference.adapter import (
    ADAPTER_API, MAX_EMBEDDING_RESPONSE, csv_digest, input_csv, validate_response,
)
from hostquery.schema import SCHEMA, envelope
from deploy.inference.explanation_worker import ExplanationWorker

SHAP_TIMEOUT_SECONDS = 900

MAX_BODY = 8 * 1024 * 1024


def verified_artifacts(root, version, expected_digest):
    root = root.resolve()
    manifest = (root / "manifest.json").read_bytes()
    if not hmac.compare_digest(hashlib.sha256(manifest).hexdigest(), expected_digest):
        raise ValueError("Artifact manifest SHA-256 mismatch")
    data = json.loads(manifest)
    if data["version"] != version or not isinstance(data["files"], dict) or not data["files"]:
        raise ValueError("Wrong version or empty artifact manifest")
    result = {}
    for name, expected in data["files"].items():
        file = root / name
        if (not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)
                or not file.resolve().is_relative_to(root) or not file.is_file()):
            raise ValueError("Invalid artifact entry")
        with file.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if not hmac.compare_digest(actual, expected):
            raise ValueError("Artifact SHA-256 mismatch")
        result[name] = file
    return result


@asynccontextmanager
async def lifespan(app):
    version = os.getenv("PT_MODEL_VERSION", "traffic-profile-v1")
    default_adapter = "deploy.inference.codebook" if version == "multiday-codebook-v1" else "deploy.inference.traffic_profile"
    module = os.getenv("PT_MODEL_ADAPTER", default_adapter)
    digest = os.getenv("PT_MODEL_MANIFEST_SHA256") or None
    if digest:
        artifacts = verified_artifacts(Path(os.environ["PT_MODEL_DIR"]), version, digest)
    elif module == "deploy.inference.traffic_profile":
        artifacts = {}
    else:
        raise ValueError("External adapters require a verified artifact manifest")
    adapter = importlib.import_module(module).load(artifacts, version)
    if adapter.metadata.get("model_version") != version:
        raise ValueError("Adapter model version differs from configuration")
    app.state.adapter = adapter
    app.state.manifest_digest = digest
    app.state.version = version
    app.state.lock = asyncio.Lock()
    app.state.explanation_jobs = {}
    app.state.explanation_tasks = set()
    app.state.explanation_worker = (ExplanationWorker(module, os.environ.get("PT_MODEL_DIR"), version, digest)
                                    if callable(getattr(adapter, "explain_pair", None)) else None)
    try:
        yield
    finally:
        # Stop the child first, unblocking any pipe read before awaiting tasks.
        if app.state.explanation_worker is not None:
            await asyncio.to_thread(app.state.explanation_worker.close)
        for task in tuple(app.state.explanation_tasks):
            task.cancel()
        await asyncio.gather(*app.state.explanation_tasks, return_exceptions=True)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.post("/v1/explanations")
async def start_explanation(request: Request):
    worker = app.state.explanation_worker
    if worker is None:
        return JSONResponse({"error": "The loaded model does not support pair SHAP"}, status_code=501)
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return JSONResponse({"error": "Expected JSON"}, status_code=415)
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY:
            return JSONResponse({"error": "Request too large"}, status_code=413)
    try:
        payload = json.loads(body)
        csv = input_csv(payload)
        first, second = payload["a"], payload["b"]
        grouping = payload.get("grouping", "protocol")
        if grouping not in ("service", "protocol"):
            raise ValueError("Invalid grouping")
        if (not all(isinstance(host, str) and 0 < len(host) <= 500 for host in (first, second))
                or first == second):
            raise ValueError("Invalid pair")
    except (ValueError, KeyError, TypeError, RecursionError):
        return JSONResponse({"error": "Expected CSV and two host IDs"}, status_code=422)
    fingerprint = (csv_digest(csv), first, second, app.state.version, app.state.manifest_digest, grouping)
    jobs = app.state.explanation_jobs
    for key in list(jobs):
        if monotonic() - jobs[key]["created"] > 3600 and jobs[key]["status"] != "running":
            del jobs[key]
    for key, job in jobs.items():
        if job["fingerprint"] == fingerprint and job["status"] in {"running", "complete"}:
            return JSONResponse({"id": key, "status": job["status"]}, status_code=202)
    if worker.busy:
        return JSONResponse({"error": "Explanation worker busy"}, status_code=503)
    worker.busy = True
    while len(jobs) >= 16:
        oldest = next(key for key, job in jobs.items() if job["status"] != "running")
        del jobs[oldest]
    key = token_urlsafe(24)
    job = jobs[key] = {"status": "running", "created": monotonic(), "fingerprint": fingerprint,
                       "completed": 0, "total": 256}
    def progress(done, total):
        job.update(completed=done, total=total)
    async def compute():
        try:
            async with asyncio.timeout(SHAP_TIMEOUT_SECONDS):
                result = await worker.compute(csv, first, second, progress, grouping=grouping)
            result["input_sha256"] = fingerprint[0]
            result["artifact_manifest_sha256"] = app.state.manifest_digest
            result.pop("sha256", None)
            result["sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True,
                                            separators=(",", ":")).encode()).hexdigest()
            job.update(status="complete", result=result, completed=result["model_calls"], total=result["model_calls"])
        except TimeoutError:
            await asyncio.to_thread(worker.close)
            job.update(status="failed", error="The model explanation exceeded its time limit")
        except ValueError:
            job.update(status="failed", error="Invalid model observation or host pair")
        except Exception:
            # Discard model caches after a failed calculation or broken IPC.
            logging.getLogger("pt.inference").exception("Model explanation failed")
            await asyncio.to_thread(worker.close)
            job.update(status="failed", error="The model explanation could not be calculated")
        finally:
            worker.busy = False
    task = asyncio.create_task(compute())
    app.state.explanation_tasks.add(task)
    task.add_done_callback(app.state.explanation_tasks.discard)
    return JSONResponse({"id": key, "status": "running"}, status_code=202)


@app.get("/v1/explanations/{key}")
async def read_explanation(key: str):
    job = app.state.explanation_jobs.get(key)
    if job is not None and job["status"] != "running" and monotonic() - job["created"] > 3600:
        del app.state.explanation_jobs[key]
        job = None
    if job is None:
        return JSONResponse({"error": "Explanation expired or not found"}, status_code=404)
    return {name: job[name] for name in ("status", "completed", "total", "result", "error") if name in job}


@app.get("/ready")
async def ready():
    return {"status": "ready", "version": app.state.version}


@app.post("/v1/predict")
async def predict(request: Request):
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return JSONResponse({"error": "Expected JSON object"}, status_code=415)
    # Serialize predict calls only; SHAP owns a separate model in a spawned process.
    async with app.state.lock:
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_BODY:
                return JSONResponse({"error": "Request too large"}, status_code=413)
            body.extend(chunk)
        try:
            csv = input_csv(json.loads(body))
        except (ValueError, RecursionError):
            return JSONResponse({"error": "Invalid CSV input"}, status_code=422)
        adapter = app.state.adapter
        try:
            prepared = await run_in_threadpool(adapter.preprocess, csv)
        except (ValueError, OverflowError, RecursionError):
            return JSONResponse({"error": "Invalid CSV input"}, status_code=422)

        def infer():
            items = adapter.infer(prepared)
            adapter.validate_output(prepared, items)
            digest = csv_digest(csv)
            provenance = {**adapter.metadata, "schema": SCHEMA, "source": "csv", "synthetic": False,
                          "adapter_api": ADAPTER_API, "artifact_manifest_sha256": app.state.manifest_digest,
                          "input_sha256": digest, "hosts": len(items)}
            result = envelope("dataset", provenance=provenance, dataset=items, kind="vectors",
                              query={"method": provenance["method"]},
                              stats={"hosts": len(items), "dimensions": provenance["dimensions"]})
            return validate_response(result, digest)

        try:
            result = await run_in_threadpool(infer)
        except (TypeError, ValueError, OverflowError, KeyError):
            return JSONResponse({"error": "Invalid model output"}, status_code=502)
        response = JSONResponse(result)
        if len(response.body) > MAX_EMBEDDING_RESPONSE:
            return JSONResponse({"error": "Response too large"}, status_code=413)
        return response
