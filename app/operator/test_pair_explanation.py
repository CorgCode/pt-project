import copy
import io
import json
import math
from time import sleep
import urllib.error
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from app.operator.database import DatabaseAccounts
from app.operator.test_database import migrated
from app.operator.explanations import validate_explanation
from app.operator.web import create_app
from deploy.inference.service import app as model_app

ORIGIN = "https://pt.example.test"
CSV = "src,dst,bytes\na,b,100\nb,c,50\n"


class ContractEncoder:
    metadata = {"method": "multiday_codebook", "model_version": "multiday-codebook-test", "dimensions": 896}

    def preprocess(self, csv):
        return None, ["a", "b", "c"], 0, 10

    def explain_pair(self, prepared, first, second, progress, grouping="service"):
        progress(1, 1)
        values = {"a": [1., 0.], "b": [.4, math.sqrt(.84)], "c": [.1, math.sqrt(.99)]}
        items = [{"id": host, "v": vector + [0.] * 894, "norm": 1.} for host, vector in values.items()]
        outputs = {key: {"base_value": 0., "value": value, "additivity_error": 0.,
                         "contributions": [{"key": i, "label": f"Group {i}", "value": value if i == 0 else 0.}
                                           for i in range(8)]}
                   for key, value in [("pair_cosine", .4), ("nearest_margin", .3)]}
        return {"schema": "pair-shap/1", "method": "exact_group_shap", "grouping": grouping, "model": self.metadata,
                "a": first, "b": second, "reference": "c", "runner": "c", "population": ["a", "b", "c"],
                "embeddings": items, "rank": 1, "model_calls": 1, "outputs": outputs,
                "ranking": [{"id": "b", "cosine": .4}, {"id": "c", "cosine": .1}]}


class ContractWorker:
    busy = False

    async def compute(self, csv, first, second, progress, grouping="service"):
        encoder = model_app.state.adapter
        prepared = encoder.preprocess(csv)
        return encoder.explain_pair(prepared, first, second, progress, grouping=grouping)

    def close(self):
        pass


def install_contract_encoder():
    model_app.state.adapter = ContractEncoder()
    model_app.state.explanation_worker = ContractWorker()


def wait_result(client, route):
    for _ in range(100):
        response = client.get(route)
        if response.json().get("status") != "running":
            return response
        sleep(.005)
    pytest.fail("explanation did not finish")


def test_async_service_caches_without_taking_predict_lock(monkeypatch):
    monkeypatch.delenv("PT_MODEL_MANIFEST_SHA256", raising=False)
    monkeypatch.delenv("PT_MODEL_ADAPTER", raising=False)
    monkeypatch.setenv("PT_MODEL_VERSION", "traffic-profile-v1")
    with TestClient(model_app) as client:
        assert client.post("/v1/explanations", json={"csv": CSV, "a": "a", "b": "b"}).status_code == 501
        install_contract_encoder()
        assert client.post("/v1/explanations", json={"csv": CSV, "a": "a", "b": "a"}).status_code == 422
        first = client.post("/v1/explanations", json={"csv": CSV, "a": "a", "b": "b"})
        assert first.status_code == 202
        route = "/v1/explanations/" + first.json()["id"]
        result = wait_result(client, route).json()
        assert result["status"] == "complete"
        from deploy.inference.adapter import csv_digest
        ticket = {"digest": csv_digest(CSV), "a": "a", "b": "b"}
        validate_explanation(result["result"], ticket)
        assert not model_app.state.lock.locked()
        cached = client.post("/v1/explanations", json={"csv": CSV, "a": "a", "b": "b"}).json()
        assert cached["id"] == first.json()["id"]
        changed = client.post("/v1/explanations", json={"csv": CSV, "a": "a", "b": "b", "grouping": "service"})
        assert changed.status_code == 202
        assert changed.json()["id"] != first.json()["id"]
        other = wait_result(client, "/v1/explanations/" + changed.json()["id"]).json()["result"]
        assert other["grouping"] == "service"
        assert result["result"]["grouping"] == "protocol"
        with pytest.raises(ValueError, match="grouping"):
            validate_explanation(other, {**ticket, "grouping": "protocol"})
        assert client.post("/v1/explanations", json={"csv": CSV, "a": "a", "b": "b", "grouping": "unknown"}).status_code == 422
        damaged = copy.deepcopy(result["result"])
        damaged["outputs"]["pair_cosine"]["value"] += .1
        with pytest.raises(ValueError):
            validate_explanation(damaged, ticket)
        assert client.get("/v1/explanations/missing").status_code == 404


def test_gateway_auth_origin_owner_and_verified_model_result(tmp_path, monkeypatch, migrated):
    monkeypatch.delenv("PT_MODEL_MANIFEST_SHA256", raising=False)
    monkeypatch.delenv("PT_MODEL_ADAPTER", raising=False)
    monkeypatch.setenv("PT_MODEL_VERSION", "traffic-profile-v1")
    accounts = DatabaseAccounts(migrated)
    for name in ("one", "two"):
        accounts.add(name, "example test passphrase")
    gateway = create_app(tmp_path, ORIGIN, "http://model/v1/predict", engine=migrated)
    with TestClient(model_app) as model, TestClient(gateway, base_url=ORIGIN) as one, TestClient(gateway, base_url=ORIGIN) as two:
        install_contract_encoder()
        def upstream(request, timeout):
            path = urlsplit(request.full_url).path
            response = model.post(path, content=request.data, headers={"Content-Type": "application/json"}) if request.data else model.get(path)
            if response.status_code >= 400:
                raise urllib.error.HTTPError(request.full_url, response.status_code, "model error", {}, None)
            return io.BytesIO(response.content)
        monkeypatch.setattr("app.operator.explanations.urllib.request.urlopen", upstream)
        payload = {"csv": CSV, "a": "a", "b": "b", "grouping": "service"}
        headers = {"Origin": ORIGIN}
        assert one.post("/api/explanations", json=payload, headers=headers).status_code == 401
        for client, name in ((one, "one"), (two, "two")):
            assert client.post("/lab/login/", data={"name": name, "password": "example test passphrase"},
                               headers={**headers, "Accept": "application/json"}).status_code == 200
        assert one.post("/api/explanations", json=payload).status_code == 403
        started = one.post("/api/explanations", json=payload, headers=headers)
        assert started.status_code == 202
        route = "/api/explanations/" + started.json()["id"]
        assert two.get(route).status_code == 404
        result = wait_result(one, route)
        assert result.status_code == 200
        assert result.json()["status"] == "complete"
        assert result.json()["result"]["outputs"]["nearest_margin"]["value"] == pytest.approx(.3)
        assert result.json()["result"]["grouping"] == "service"
        for malformed in ([], {"status": "complete", "result": []}):
            # Completed results are durable snapshots; inspect a fresh ticket's upstream reply.
            monkeypatch.setattr("app.operator.explanations.urllib.request.urlopen", upstream)
            pending = one.post("/api/explanations", json=payload, headers=headers)
            pending_route = "/api/explanations/" + pending.json()["id"]
            body = json.dumps(malformed).encode()
            monkeypatch.setattr("app.operator.explanations.urllib.request.urlopen",
                                lambda *args, **kwargs: io.BytesIO(body))
            assert one.get(pending_route).status_code == 502
            assert one.get(route).json() == result.json()
        monkeypatch.setattr("app.operator.explanations.urllib.request.urlopen",
                            lambda *args, **kwargs: io.BytesIO(b"[]"))
        assert one.post("/api/explanations", json=payload, headers=headers).status_code == 502


def test_preprocessing_failure_does_not_block_subsequent_predictions(monkeypatch):
    monkeypatch.delenv("PT_MODEL_MANIFEST_SHA256", raising=False)
    monkeypatch.delenv("PT_MODEL_ADAPTER", raising=False)
    monkeypatch.setenv("PT_MODEL_VERSION", "traffic-profile-v1")
    with TestClient(model_app) as client:
        original = model_app.state.adapter
        adapter = ContractEncoder()
        def fail(csv):
            raise RuntimeError("encoder preparation failed")
        monkeypatch.setattr(adapter, "preprocess", fail)
        model_app.state.adapter = adapter
        model_app.state.explanation_worker = ContractWorker()
        started = client.post("/v1/explanations", json={"csv": CSV, "a": "a", "b": "b"})
        result = wait_result(client, "/v1/explanations/" + started.json()["id"]).json()
        assert result["status"] == "failed"
        assert not model_app.state.explanation_worker.busy
        assert not model_app.state.lock.locked()
        model_app.state.adapter = original
        assert client.post("/v1/predict", json={"csv": CSV}).status_code == 200
        install_contract_encoder()
        started = client.post("/v1/explanations", json={"csv": CSV, "a": "a", "b": "b"})
        route = "/v1/explanations/" + started.json()["id"]
        assert wait_result(client, route).json()["status"] == "complete"
        model_app.state.explanation_jobs[started.json()["id"]]["created"] -= 3601
        assert client.get(route).status_code == 404


def test_predict_waits_for_encoder_instead_of_returning_busy_503(monkeypatch):
    import asyncio
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    monkeypatch.delenv("PT_MODEL_MANIFEST_SHA256", raising=False)
    monkeypatch.delenv("PT_MODEL_ADAPTER", raising=False)
    monkeypatch.setenv("PT_MODEL_VERSION", "traffic-profile-v1")

    async def scenario():
        async with model_app.router.lifespan_context(model_app):
            transport = httpx.ASGITransport(app=model_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://model") as client:
                await model_app.state.lock.acquire()
                pending = asyncio.create_task(client.post("/v1/predict", json={"csv": CSV}))
                try:
                    await asyncio.sleep(.05)
                    assert not pending.done(), "predict must wait for the busy encoder"
                finally:
                    model_app.state.lock.release()
                response = await asyncio.wait_for(pending, timeout=5)
                assert response.status_code == 200, response.text
                assert response.json()["provenance"]["method"] == "traffic_profile"
    asyncio.run(scenario())


@pytest.mark.parametrize("damage", ["distance", "background"])
def test_distance_and_background_validation_against_saved_model_vectors(damage):
    from pathlib import Path
    import hashlib
    result = json.loads((Path(__file__).resolve().parents[2] /
                         "noomo-ui/model/assets/leader-day90-pair.json").read_text())
    cosine = result["outputs"]["pair_cosine"]
    result["outputs"]["pair_distance"] = {
        "value": 1 - cosine["value"], "base_value": 1 - cosine["base_value"],
        "contributions": [{**row, "value": -row["value"]} for row in cosine["contributions"]],
    }
    result["background_hosts"] = [result["reference"]]
    result["background_size"] = 1
    ticket = {"a": result["a"], "b": result["b"], "digest": result["input_sha256"]}

    def seal():
        data = {key: value for key, value in result.items() if key != "sha256"}
        result["sha256"] = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    seal()
    validate_explanation(result, ticket)
    if damage == "distance":
        # Still additive, but no longer the distance between the returned embeddings.
        result["outputs"]["pair_distance"]["base_value"] += .1
        result["outputs"]["pair_distance"]["value"] += .1
    else:
        result["background_hosts"] = [result["a"]]
    seal()
    with pytest.raises(ValueError, match="Distance SHAP|background sample"):
        validate_explanation(result, ticket)


def test_saved_service_and_protocol_share_the_exact_model_vectors():
    from pathlib import Path
    import hashlib
    root = Path(__file__).resolve().parents[2] / "noomo-ui/model/assets"
    base = json.loads((root / "leader-day90-pair.json").read_text())
    patch = json.loads((root / "leader-day90-service.json").read_text())
    assert patch["base_sha256"] == base["sha256"]
    assert not {"embeddings", "population", "ranking"} & patch["result"].keys()
    for result in [base, {**base, **patch["result"]}]:
        data = {key: value for key, value in result.items() if key != "sha256"}
        assert hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == result["sha256"]
        validate_explanation(result, {"a": base["a"], "b": base["b"], "digest": base["input_sha256"], "grouping": result["grouping"]})
