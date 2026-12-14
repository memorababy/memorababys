from __future__ import annotations

from fastapi.testclient import TestClient

from memora.api.app import create_app
from memora.config import Settings


def test_api_ingest_then_fetch_round_trip(tmp_path):
    settings = Settings(database_path=tmp_path / "api.sqlite3", namespace="api-test")
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/v1/ingest",
            json={
                "text": "Synthetic API memory about Linus.",
                "source_kind": "chat",
                "source_name": "Synthetic API test",
                "idempotency_key": "api-request-1",
                "language": "en",
            },
        )
        assert response.status_code == 201
        created = response.json()
        assert created["created"] is True
        assert created["segment_count"] == 1

        fetched = client.get(f"/v1/episodes/{created['episode_id']}")
        assert fetched.status_code == 200
        assert fetched.json()["text"] == "Synthetic API memory about Linus."
        assert fetched.json()["segments"][0]["start_char"] == 0


def test_api_idempotency_conflict_returns_safe_error(tmp_path):
    settings = Settings(database_path=tmp_path / "api.sqlite3", namespace="api-test")
    with TestClient(create_app(settings)) as client:
        first = client.post(
            "/v1/ingest",
            json={"text": "First synthetic memory.", "idempotency_key": "same-key"},
        )
        assert first.status_code == 201

        second = client.post(
            "/v1/ingest",
            json={"text": "Different synthetic memory.", "idempotency_key": "same-key"},
        )
        assert second.status_code == 409
        assert second.json()["detail"] == {"code": "ingest_conflict"}


def test_api_rejects_unknown_fields_and_returns_health(tmp_path):
    settings = Settings(database_path=tmp_path / "api.sqlite3", namespace="api-test")
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post(
            "/v1/ingest",
            json={"text": "Synthetic memory.", "data_class": "real"},
        )
        assert response.status_code == 422


def test_api_scopes_episode_lookup_to_namespace(tmp_path):
    database_path = tmp_path / "api.sqlite3"
    with TestClient(create_app(Settings(database_path=database_path, namespace="one"))) as first_client:
        response = first_client.post("/v1/ingest", json={"text": "Synthetic note."})
        episode_id = response.json()["episode_id"]

    with TestClient(create_app(Settings(database_path=database_path, namespace="two"))) as second_client:
        response = second_client.get(f"/v1/episodes/{episode_id}")
        assert response.status_code == 404
