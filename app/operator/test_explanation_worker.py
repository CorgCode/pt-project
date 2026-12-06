"""Exercise a real spawned process; fake weights are only a test fixture."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
from time import monotonic, sleep

try:
    import httpx2 as httpx
except ImportError:
    import httpx
import pytest

from app.operator.test_pair_explanation import ContractEncoder, CSV
from deploy.inference.service import app


class BlockingEncoder(ContractEncoder):
    metadata = {**ContractEncoder.metadata, "model_version": "worker-test-v1"}

    def __init__(self, directory):
        self.directory = directory

    def preprocess(self, csv):
        if csv == "bad":
            raise ValueError("bad input")
        return super().preprocess(csv)

    def infer(self, prepared):
        return self.explain_pair(prepared, "a", "b", lambda *_: None)["embeddings"]

    def validate_output(self, prepared, items):
        assert [row["id"] for row in items] == prepared[1]

    def explain_pair(self, prepared, first, second, progress, grouping="service"):
        # Only the spawned child blocks; the predict instance must remain free.
        if os.getpid() != int((self.directory / "parent-pid").read_text()):
            (self.directory / "worker-pid").write_text(str(os.getpid()))
            progress(1, 2)
            deadline = monotonic() + 15
            while not (self.directory / "release").exists():
                if monotonic() > deadline:
                    raise RuntimeError("test release timed out")
                sleep(.01)
        return super().explain_pair(prepared, first, second, progress, grouping=grouping)


def load(artifacts, version):
    assert version == "worker-test-v1"
    return BlockingEncoder(artifacts["fixture"].parent)


@pytest.fixture
def worker_configuration(tmp_path, monkeypatch):
    (tmp_path / "fixture").write_bytes(b"test weights, not a Codebook checkpoint")
    (tmp_path / "parent-pid").write_text(str(os.getpid()))
    manifest = json.dumps({"version": "worker-test-v1", "files": {
        "fixture": hashlib.sha256((tmp_path / "fixture").read_bytes()).hexdigest()}}).encode()
    (tmp_path / "manifest.json").write_bytes(manifest)
    monkeypatch.setenv("PT_MODEL_ADAPTER", __name__)
    monkeypatch.setenv("PT_MODEL_VERSION", "worker-test-v1")
    monkeypatch.setenv("PT_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("PT_MODEL_MANIFEST_SHA256", hashlib.sha256(manifest).hexdigest())
    return tmp_path


def test_predict_finishes_while_shap_is_blocked_in_another_process(worker_configuration):
    async def scenario():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://model") as client:
                before = await client.post('/v1/predict', json={"csv": CSV})
                assert before.status_code == 200
                started = await client.post('/v1/explanations', json={"csv": CSV, "a": "a", "b": "b"})
                assert started.status_code == 202
                route = '/v1/explanations/' + started.json()['id']
                for _ in range(500):
                    status = (await client.get(route)).json()
                    if status['completed'] == 1 or status['status'] != 'running':
                        break
                    await asyncio.sleep(.02)
                assert status['status'] == 'running' and status['completed'] == 1, status
                assert int((worker_configuration / 'worker-pid').read_text()) != os.getpid()
                assert not app.state.lock.locked()
                response = await asyncio.wait_for(client.post('/v1/predict', json={"csv": CSV}), timeout=2)
                assert response.status_code == 200
                assert response.json() == before.json()
                assert (await client.get(route)).json()['status'] == 'running'
                # A second SHAP is bounded independently of predict.
                busy = await client.post('/v1/explanations', json={"csv": CSV, "a": "a", "b": "c"})
                assert busy.status_code == 503
                (worker_configuration / 'release').touch()
                for _ in range(100):
                    status = (await client.get(route)).json()
                    if status['status'] != 'running':
                        break
                    await asyncio.sleep(.02)
                assert status['status'] == 'complete', status
                assert status['result']['embeddings'] == response.json()['dataset']
        assert app.state.explanation_worker.process is None
        assert not app.state.explanation_tasks
    asyncio.run(scenario())


def test_worker_recovers_after_invalid_input_and_process_exit(worker_configuration):
    async def scenario():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://model") as client:
                async def start(csv=CSV):
                    response = await client.post('/v1/explanations', json={"csv": csv, "a": "a", "b": "b"})
                    assert response.status_code == 202
                    return '/v1/explanations/' + response.json()['id']

                async def wait(route, completed=False):
                    for _ in range(500):
                        status = (await client.get(route)).json()
                        if status['status'] != 'running' or (not completed and status['completed']):
                            return status
                        await asyncio.sleep(.02)
                    pytest.fail('worker did not respond')

                invalid = await wait(await start('bad'), completed=True)
                assert invalid['status'] == 'failed' and 'Invalid model observation' in invalid['error']
                route = await start()
                assert (await wait(route))['status'] == 'running'
                app.state.explanation_worker.process.kill()
                assert (await wait(route, completed=True))['status'] == 'failed'
                assert (await client.post('/v1/predict', json={"csv": CSV})).status_code == 200
                (worker_configuration / 'release').touch()
                assert (await wait(await start(), completed=True))['status'] == 'complete'
    asyncio.run(scenario())


def test_timed_out_shap_worker_is_stopped_and_can_restart(worker_configuration, monkeypatch):
    from deploy.inference import service
    monkeypatch.setattr(service, 'SHAP_TIMEOUT_SECONDS', .1)

    async def scenario():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://model') as client:
                async def start_and_wait():
                    started = await client.post('/v1/explanations', json={'csv': CSV, 'a': 'a', 'b': 'b'})
                    assert started.status_code == 202
                    route = '/v1/explanations/' + started.json()['id']
                    for _ in range(500):
                        status = (await client.get(route)).json()
                        if status['status'] != 'running':
                            return status
                        await asyncio.sleep(.02)
                    pytest.fail('SHAP time limit did not release the worker')

                failed = await start_and_wait()
                assert failed['status'] == 'failed' and 'time limit' in failed['error']
                assert app.state.explanation_worker.process is None
                assert not app.state.explanation_worker.busy
                assert not app.state.lock.locked()
                prediction = await asyncio.wait_for(client.post('/v1/predict', json={'csv': CSV}), timeout=2)
                assert prediction.status_code == 200
                monkeypatch.setattr(service, 'SHAP_TIMEOUT_SECONDS', 900)
                (worker_configuration / 'release').touch()
                assert (await start_and_wait())['status'] == 'complete'
    asyncio.run(scenario())
