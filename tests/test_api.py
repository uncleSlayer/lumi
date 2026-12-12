import pytest
from fastapi.testclient import TestClient

from conftest import FakeEmbedder
from lumi import deps
from lumi.app import app
from lumi.ingest import ingest_source
from lumi.store import DimensionMismatch


def test_ask(monkeypatch, settings, store, embedder):
    ingest_source("handbook", settings, store, embedder)
    monkeypatch.setattr(deps, "settings", lambda: settings)
    monkeypatch.setattr(deps, "store", lambda: store)
    monkeypatch.setattr(deps, "embedder", lambda: embedder)
    r = TestClient(app).post("/api/ask", json={"question": "how do I get VPN access"})
    assert r.status_code == 200
    assert r.json()["sources"][0]["url"] == "https://wiki.lumenfold.example.com/display/IT/VPN"


def test_question_too_short():
    assert TestClient(app).post("/api/ask", json={"question": "?"}).status_code == 422


def test_startup_refuses_a_dimension_mismatch(monkeypatch, store):
    monkeypatch.setattr(deps, "store", lambda: store)
    monkeypatch.setattr(deps, "embedder", lambda: FakeEmbedder(dim=1024))
    with pytest.raises(DimensionMismatch, match="lumi.migrate"):
        with TestClient(app):
            pass
