"""Model UI gateway contracts, exercised against PostgreSQL."""
import json
import os

import pytest
from fastapi.testclient import TestClient
from app.operator.database import DatabaseAccounts
from app.operator.test_database import migrated
from app.operator.web import create_app

pytestmark = pytest.mark.skipif(not os.getenv("PT_TEST_DATABASE_URL"), reason="Needs disposable PostgreSQL")
ORIGIN = "https://pt.example.test"


def test_model_access_requires_a_session_for_new_calculations(tmp_path, migrated):
    assert migrated.dialect.name == "postgresql"
    DatabaseAccounts(migrated).add("model-user", "example test passphrase")
    app = create_app(tmp_path, ORIGIN, "http://inference:8001/v1/predict", engine=migrated)
    with TestClient(app, base_url=ORIGIN) as client:
        assert client.get("/api/model-access").json() == {"configured": True, "authenticated": False}
        signed = client.post("/lab/login/?next=/demo/", data={"name": "model-user", "password": "example test passphrase"},
                             headers={"origin": ORIGIN}, follow_redirects=False)
        assert signed.headers["location"] == "/demo/"
        assert client.get("/api/model-access").json()["authenticated"] is True
        assert client.get("/lab/login/?next=https://evil.test", follow_redirects=False).headers["location"] == "/lab/"


def test_model_login_preserves_only_the_known_return_page(tmp_path, migrated):
    assert migrated.dialect.name == "postgresql"
    app = create_app(tmp_path, ORIGIN, engine=migrated)
    with TestClient(app, base_url=ORIGIN) as client:
        html = client.get("/lab/login/?next=/demo/").text
        assert 'action="/lab/login/?next=/demo/"' in html
        assert 'href="/lab/register/?next=/demo/"' in html
        assert client.get("/api/model-access").json()["configured"] is False
        assert "evil.test" not in client.get("/lab/login/?next=https://evil.test").text


def test_pending_shap_ticket_survives_api_restart_and_stays_owner_scoped(tmp_path, migrated, monkeypatch):
    import io
    def upstream(request, **_):
        return io.BytesIO(json.dumps({"id": "original-upstream-ticket", "status": "running"}).encode())
    monkeypatch.setattr("app.operator.explanations.urllib.request.urlopen", upstream)
    accounts = DatabaseAccounts(migrated)
    for name in ("one", "two"):
        accounts.add(name, "example test passphrase")
    headers = {"origin": ORIGIN, "accept": "application/json"}
    def app():
        return create_app(tmp_path, ORIGIN, "http://inference:8001/v1/predict", engine=migrated)
    with TestClient(app(), base_url=ORIGIN) as first:
        first.post("/lab/login/", data={"name": "one", "password": "example test passphrase"}, headers=headers)
        created = first.post("/api/explanations", json={"csv": "src,dst\na,b", "a": "a", "b": "b"}, headers=headers)
        assert created.status_code == 202
        key = created.json()["id"]
        cookies = dict(first.cookies)
    with TestClient(app(), base_url=ORIGIN, cookies=cookies) as restarted:
        assert restarted.get("/api/explanations/" + key).json()["status"] == "running"
        restarted.post("/lab/login/", data={"name": "two", "password": "example test passphrase"}, headers=headers)
        assert restarted.get("/api/explanations/" + key).status_code == 404


def test_saved_example_responses_are_not_reused_from_browser_cache(tmp_path, migrated):
    with TestClient(create_app(tmp_path, ORIGIN, engine=migrated), base_url=ORIGIN) as client:
        for path in ["/demo/", "/model/assets/leader-day90-pair.json", "/model/assets/leader-day90-service.json"]:
            response = client.get(path)
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
