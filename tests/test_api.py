from __future__ import annotations

import asyncio
import base64
import sqlite3
from contextlib import contextmanager

from fastapi.testclient import TestClient

from memora.api.app import MAX_REQUEST_BODY_BYTES, RequestBodyLimitMiddleware, create_app
from memora.config import Settings

API_TOKEN = "memora-test-api-token-" + "x" * 32


def _settings(**kwargs):
    return Settings(api_access_tokens=(("test-client", API_TOKEN),), **kwargs)


def test_api_ingest_then_fetch_round_trip(tmp_path):
    settings = _settings(database_path=tmp_path / "api.sqlite3", namespace="api-test")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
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
    settings = _settings(database_path=tmp_path / "api.sqlite3", namespace="api-test")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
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
    settings = _settings(database_path=tmp_path / "api.sqlite3", namespace="api-test")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post(
            "/v1/ingest",
            json={"text": "Synthetic memory.", "data_class": "real"},
        )
        assert response.status_code == 422


def test_api_scopes_episode_lookup_to_namespace(tmp_path):
    database_path = tmp_path / "api.sqlite3"
    first_settings = _settings(database_path=database_path, namespace="one")
    with TestClient(
        create_app(first_settings), headers={"X-Memora-API-Key": API_TOKEN}
    ) as first_client:
        response = first_client.post("/v1/ingest", json={"text": "Synthetic note."})
        episode_id = response.json()["episode_id"]

    second_settings = _settings(database_path=database_path, namespace="two")
    with TestClient(
        create_app(second_settings), headers={"X-Memora-API-Key": API_TOKEN}
    ) as second_client:
        response = second_client.get(f"/v1/episodes/{episode_id}")
        assert response.status_code == 404


def test_api_accepts_structured_claims_and_is_idempotent(tmp_path):
    settings = _settings(database_path=tmp_path / "api.sqlite3", namespace="api-claims")
    text = 'Linus said: "I eat cakes."'
    start = text.index("I eat cakes")
    payload = {
        "extractor_name": "deepseek-teacher",
        "extractor_version": "sample-0",
        "entities": [{
            "ref": "linus",
            "entity_type": "person",
            "name": "Linus",
            "mentions": [{"start_char": 0, "end_char": 5, "confidence": 0.99}],
        }],
        "claims": [{
            "subject_ref": "linus",
            "predicate_id": "has_attribute",
            "object_value": "eats cakes",
            "evidence": [{
                "start_char": start,
                "end_char": start + len("I eat cakes"),
                "quote": "I eat cakes",
                "mode": "stated",
                "extraction_confidence": 0.91,
                "attributions": [{"entity_ref": "linus", "act": "said"}],
            }],
        }],
    }
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        created = client.post("/v1/ingest", json={"text": text})
        episode_id = created.json()["episode_id"]
        first = client.post(f"/v1/episodes/{episode_id}/extractions", json=payload)
        assert first.status_code == 201
        assert first.json()["created"] is True
        assert first.json()["stats"]["claims_created"] == 1

        replay = client.post(f"/v1/episodes/{episode_id}/extractions", json=payload)
        assert replay.status_code == 200
        assert replay.json()["created"] is False
        assert replay.json()["extraction_run_id"] == first.json()["extraction_run_id"]


def test_api_retrieve_returns_episode_context(tmp_path):
    settings = _settings(database_path=tmp_path / "retrieve.sqlite3", namespace="api-retrieve")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        stored = client.post(
            "/v1/ingest",
            json={"text": "Synthetic API note mentions Linus."},
        )
        assert stored.status_code == 201

        response = client.post(
            "/v1/retrieve",
            json={"query": "Linus", "limit": 5, "max_hops": 1},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["query_tokens"] == ["linus"]
        assert payload["episodes"][0]["episode_id"] == stored.json()["episode_id"]

        invalid = client.post(
            "/v1/retrieve",
            json={"query": "!!!", "unknown_field": True},
        )
        assert invalid.status_code == 422

        bool_limit = client.post("/v1/retrieve", json={"query": "Linus", "limit": True})
        bool_hops = client.post("/v1/retrieve", json={"query": "Linus", "max_hops": True})
        assert bool_limit.status_code == 422
        assert bool_hops.status_code == 422


def test_api_redaction_is_disabled_without_configured_operator_credentials(tmp_path):
    settings = _settings(database_path=tmp_path / "redaction-disabled.sqlite3", namespace="api-redaction")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        plan = client.post(
            "/v1/redactions",
            json={"target_kind": "episode", "target_id": "ep_missing", "reason_code": "subject_request"},
        )
        execute = client.post(
            "/v1/redactions/red_missing/execute",
            json={"expected_plan_sha256": "0" * 64},
        )
        assert plan.status_code == 503
        assert plan.json()["detail"] == {"code": "redaction_api_disabled"}
        assert execute.status_code == 503
        assert execute.json()["detail"] == {"code": "redaction_api_disabled"}


def test_api_redaction_requires_distinct_authenticated_operators(tmp_path):
    requester_token = "r" * 40
    approver_token = "a" * 40
    settings = _settings(
        database_path=tmp_path / "redaction.sqlite3",
        namespace="api-redaction",
        redaction_operator_tokens=(("requester", requester_token), ("approver", approver_token)),
    )
    requester_headers = {"Authorization": f"Bearer {requester_token}"}
    approver_headers = {"Authorization": f"Bearer {approver_token}"}

    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        stored = client.post("/v1/ingest", json={"text": "Synthetic API memory about Linus."})
        episode_id = stored.json()["episode_id"]

        unauthenticated = client.post(
            "/v1/redactions",
            json={"target_kind": "episode", "target_id": episode_id, "reason_code": "subject_request"},
        )
        invalid_credential = client.post(
            "/v1/redactions",
            json={"target_kind": "episode", "target_id": episode_id, "reason_code": "subject_request"},
            headers={"Authorization": "Bearer " + "x" * 40},
        )
        assert unauthenticated.status_code == 401
        assert invalid_credential.status_code == 401

        spoofed_identity = client.post(
            "/v1/redactions",
            json={
                "target_kind": "episode",
                "target_id": episode_id,
                "reason_code": "subject_request",
                "requested_by": "approver",
            },
            headers=requester_headers,
        )
        assert spoofed_identity.status_code == 422

        planned = client.post(
            "/v1/redactions",
            json={"target_kind": "episode", "target_id": episode_id, "reason_code": "subject_request"},
            headers=requester_headers,
        )
        assert planned.status_code == 200
        plan = planned.json()
        assert plan["status"] == "planned"
        assert plan["total_items"] > 0
        from memora.storage.db import connect

        with connect(settings.database_path, settings) as connection:
            requested_by = connection.execute(
                "SELECT requested_by FROM redactions WHERE id = ?",
                (plan["redaction_id"],),
            ).fetchone()[0]
        assert requested_by == "requester"

        wrong_digest = client.post(
            f"/v1/redactions/{plan['redaction_id']}/execute",
            json={"expected_plan_sha256": "0" * 64},
            headers=approver_headers,
        )
        assert wrong_digest.status_code == 409
        assert client.get(f"/v1/episodes/{episode_id}").status_code == 200

        self_approved = client.post(
            f"/v1/redactions/{plan['redaction_id']}/execute",
            json={"expected_plan_sha256": plan["plan_sha256"]},
            headers=requester_headers,
        )
        assert self_approved.status_code == 409
        assert client.get(f"/v1/episodes/{episode_id}").status_code == 200

        executed = client.post(
            f"/v1/redactions/{plan['redaction_id']}/execute",
            json={"expected_plan_sha256": plan["plan_sha256"]},
            headers=approver_headers,
        )
        assert executed.status_code == 200
        assert executed.json()["status"] == "completed"
        assert executed.json()["scrub_pending"] is False
        assert executed.json()["scrubbed_at"] is not None
        finalized = client.post(
            f"/v1/redactions/{plan['redaction_id']}/finalize-scrub",
            headers=approver_headers,
        )
        assert finalized.status_code == 200
        assert finalized.json()["scrub_pending"] is False
        assert finalized.json()["scrubbed_at"] == executed.json()["scrubbed_at"]
        assert client.get(f"/v1/episodes/{episode_id}").status_code == 404


def test_api_enforces_maximum_in_flight_connections(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    settings = _settings(
        database_path=tmp_path / "capacity.sqlite3",
        namespace="capacity-test",
        max_in_flight=1,
    )
    original_connect = __import__("memora.api.app", fromlist=["connect"]).connect
    entered = Event()
    release = Event()

    def blocked_connect(database_path, active_settings):
        entered.set()
        if not release.wait(timeout=5):
            raise RuntimeError("test connection wait timed out")
        return original_connect(database_path, active_settings)

    monkeypatch.setattr("memora.api.app.connect", blocked_connect)
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(client.get, "/health")
            assert entered.wait(timeout=2)
            second = client.get("/health")
            assert second.status_code == 503
            assert second.json()["detail"] == {"code": "capacity_exceeded"}
            release.set()
            assert first.result(timeout=5).status_code == 200


def test_provider_extract_endpoint_validates_and_stores_adapter_output(tmp_path):
    from memora.extractors import ProviderOutput

    class FakeProvider:
        provider_id = "fake-deepseek-1"

        def extract(self, source_text):
            quote = "I eat cakes"
            start = source_text.index(quote)
            return ProviderOutput(
                extractor_name="deepseek.test",
                extractor_version="mock-v1",
                structured_output={
                    "entities": [{
                        "ref": "linus",
                        "entity_type": "person",
                        "name": "Linus",
                        "mentions": [{"start_char": 0, "end_char": 5}],
                    }],
                    "claims": [{
                        "subject_ref": "linus",
                        "predicate_id": "has_attribute",
                        "object_value": "eats cakes",
                        "evidence": [{
                            "start_char": start,
                            "end_char": start + len(quote),
                            "quote": quote,
                            "mode": "stated",
                            "extraction_confidence": 0.9,
                            "attributions": [{"entity_ref": "linus", "act": "said"}],
                        }],
                    }],
                },
            )

    settings = _settings(database_path=tmp_path / "provider.sqlite3", namespace="provider-test")
    with TestClient(create_app(settings, extraction_provider=FakeProvider()), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        stored = client.post("/v1/ingest", json={"text": 'Linus said "I eat cakes".'})
        episode_id = stored.json()["episode_id"]

        response = client.post(f"/v1/episodes/{episode_id}/extract")
        assert response.status_code == 201
        payload = response.json()
        assert payload["extractor_name"] == "deepseek.test"
        assert payload["extractor_version"] == "mock-v1"
        assert payload["stats"]["claims_created"] == 1

        duplicate = client.post(f"/v1/episodes/{episode_id}/extract")
        assert duplicate.status_code == 200
        assert duplicate.json()["created"] is False


def test_provider_extract_endpoint_fails_closed_when_unconfigured(tmp_path):
    settings = _settings(database_path=tmp_path / "no-provider.sqlite3", namespace="no-provider")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        stored = client.post("/v1/ingest", json={"text": "A synthetic note."})
        response = client.post(f"/v1/episodes/{stored.json()['episode_id']}/extract")
        assert response.status_code == 503
        assert response.json()["detail"] == {"code": "extractor_not_configured"}


def test_api_data_routes_fail_closed_without_client_authentication(tmp_path):
    settings = Settings(database_path=tmp_path / "api-auth.sqlite3", namespace="api-auth")
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200
        response = client.post("/v1/ingest", json={"text": "Synthetic private memory."})
        assert response.status_code == 503
        assert response.json()["detail"] == {"code": "api_auth_not_configured"}


def test_api_data_routes_reject_missing_and_invalid_client_tokens(tmp_path):
    settings = _settings(database_path=tmp_path / "api-auth.sqlite3", namespace="api-auth")
    with TestClient(create_app(settings)) as client:
        missing = client.post("/v1/ingest", json={"text": "Synthetic private memory."})
        invalid = client.post(
            "/v1/ingest",
            json={"text": "Synthetic private memory."},
            headers={"X-Memora-API-Key": "x" * 40},
        )
        assert missing.status_code == 401
        assert invalid.status_code == 401
        assert missing.json()["detail"] == {"code": "api_auth_required"}
        assert invalid.json()["detail"] == {"code": "api_auth_required"}


def test_unauthenticated_requests_are_rejected_before_opening_database(tmp_path, monkeypatch):
    settings = _settings(database_path=tmp_path / "api-auth-order.sqlite3", namespace="api-auth-order")

    def unexpected_connection(*_args, **_kwargs):
        raise AssertionError("unauthenticated request opened a database connection")

    monkeypatch.setattr("memora.api.app.connect", unexpected_connection)
    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/ingest", json={"text": "Must not reach storage."})
        assert response.status_code == 401


def test_api_uses_authenticated_client_identity_for_ingest_provenance(tmp_path):
    settings = _settings(database_path=tmp_path / "caller.sqlite3", namespace="caller-test")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        response = client.post("/v1/ingest", json={"text": "Synthetic provenance test."})
        assert response.status_code == 201
        from memora.storage.db import connect

        with connect(settings.database_path, settings) as connection:
            row = connection.execute(
                """SELECT decided_by FROM origin_decisions
                   WHERE origin_id = (SELECT origin_id FROM episodes WHERE id = ?)
                   ORDER BY created_at DESC LIMIT 1""",
                (response.json()["episode_id"],),
            ).fetchone()
        assert row["decided_by"] == "test-client"


def test_api_rejects_caller_identity_spoofing_in_ingest_payload(tmp_path):
    settings = _settings(database_path=tmp_path / "caller-spoof.sqlite3", namespace="caller-spoof")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        response = client.post(
            "/v1/ingest",
            json={"text": "Synthetic provenance test.", "caller_id": "forged-client"},
        )
        assert response.status_code == 422


def test_api_rejects_oversized_declared_request_body(tmp_path):
    settings = _settings(database_path=tmp_path / "body-limit.sqlite3")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        response = client.post(
            "/v1/ingest",
            content=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 413
    assert response.json()["detail"] == {"code": "request_body_too_large"}


def test_request_body_middleware_rejects_oversized_chunked_body():
    messages = [
        {"type": "http.request", "body": b"1234", "more_body": True},
        {"type": "http.request", "body": b"5678", "more_body": False},
    ]
    sent = []
    downstream_called = False

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    async def downstream(_scope, _receive, _send):
        nonlocal downstream_called
        downstream_called = True

    middleware = RequestBodyLimitMiddleware(downstream, max_bytes=6, max_concurrent=1)
    asyncio.run(middleware({"type": "http", "headers": []}, receive, send))

    assert downstream_called is False
    assert sent[0]["status"] == 413
    assert b"request_body_too_large" in sent[1]["body"]


def test_request_body_middleware_rejects_ambiguous_content_length():
    sent = []

    async def receive():
        raise AssertionError("body must not be read for ambiguous framing")

    async def send(message):
        sent.append(message)

    async def downstream(_scope, _receive, _send):
        raise AssertionError("downstream application must not run")

    middleware = RequestBodyLimitMiddleware(downstream, max_bytes=10, max_concurrent=1)
    scope = {
        "type": "http",
        "headers": [(b"content-length", b"1"), (b"content-length", b"1")],
    }
    asyncio.run(middleware(scope, receive, send))

    assert sent[0]["status"] == 400
    assert b"invalid_content_length" in sent[1]["body"]


def test_api_bc_retrieves_semantic_fragment_and_stores_messy_paragraph(tmp_path):
    class FixedEmbedder:
        model_id = "api-test-4d-v1"

        def embed(self, texts):
            return [
                (1.0, 0.0, 0.0, 0.0)
                if any(term in text.casefold() for term in ("dog", "canine", "puppy"))
                else (0.0, 1.0, 0.0, 0.0)
                for text in texts
            ]

    settings = _settings(database_path=tmp_path / "bc-api.sqlite3", namespace="api-bc")
    embedder = FixedEmbedder()
    with TestClient(
        create_app(settings, embedding_provider=embedder),
        headers={"X-Memora-API-Key": API_TOKEN},
    ) as client:
        old = client.post(
            "/v1/ingest",
            json={"text": "Alex adopted a dog from the shelter."},
        )
        assert old.status_code == 201
        old_id = old.json()["episode_id"]

        messy = (
            'No bro, that is unrelated. '
            '"I grab a stick and throw it near the canine." '
            'Hey guys relax. "Gabe Newell is the goat."'
        )
        response = client.post(
            "/v1/bc",
            json={"text": messy, "limit": 10, "max_hops": 2},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["stored"] is True
        assert payload["episode_id"] != old_id
        assert payload["semantic_enabled"] is True
        assert any(
            item["memory_type"] == "episode" and item["memory_id"] == old_id
            for item in payload["related"]
        )
        assert payload["elapsed_ms"] >= 0


def test_bc_provider_inference_runs_without_an_open_database_connection(tmp_path, monkeypatch):
    from memora.api import app as app_module
    from memora.extractors import ProviderOutput

    settings = _settings(database_path=tmp_path / "bc-provider.sqlite3", namespace="bc-provider")
    active_connections = 0
    original_connect = app_module.connect

    @contextmanager
    def tracked_connect(*args, **kwargs):
        nonlocal active_connections
        connection = original_connect(*args, **kwargs)
        active_connections += 1
        try:
            yield connection
        finally:
            connection.close()
            active_connections -= 1

    monkeypatch.setattr(app_module, "connect", tracked_connect)

    class ConnectionAwareProvider:
        provider_id = "fake-deepseek"

        def __init__(self):
            self.calls = []

        def extract(self, source_text):
            assert active_connections == 0
            self.calls.append(source_text)
            return ProviderOutput(
                "deepseek.test",
                "mock-v1",
                {"entities": [], "claims": []},
            )

    provider = ConnectionAwareProvider()
    with TestClient(
        create_app(settings, extraction_provider=provider),
        headers={"X-Memora-API-Key": API_TOKEN},
    ) as client:
        response = client.post(
            "/v1/bc",
            json={"text": "A synthetic source episode.", "run_extraction": True},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["extraction_status"] == "provider_extraction_completed"
    assert payload["extraction_run_id"]
    assert provider.calls == ["A synthetic source episode."]
    assert active_connections == 0


def test_bc_rejects_store_input_false(tmp_path):
    settings = _settings(database_path=tmp_path / "bc-no-store.sqlite3", namespace="bc-no-store")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        response = client.post(
            "/v1/bc",
            json={"text": "A synthetic source episode.", "store_input": False},
        )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "store_input"]


def test_default_extraction_provider_reads_environment_keys(monkeypatch):
    from memora.api.app import _default_extraction_provider
    from memora.extractors import ProviderPool

    monkeypatch.setenv("MEMORA_DEEPSEEK_API_KEYS", '{"instance-a":"sk-test-one","instance-b":"sk-test-two"}')
    monkeypatch.setenv("MEMORA_DEEPSEEK_COOLDOWN_SECONDS", "60")
    provider = _default_extraction_provider()

    assert isinstance(provider, ProviderPool)
    assert provider.provider_ids == ("instance-a", "instance-b")


def test_state_api_ingest_returns_portable_sqlite_state_and_retrieve_requires_it(tmp_path):
    settings = _settings(database_path=tmp_path / "portable-state.sqlite3", namespace="portable-state")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        ingested = client.post(
            "/v1/state/ingest",
            json={"text": "Linus works on the Linux kernel."},
        )
        assert ingested.status_code == 200
        first = ingested.json()
        assert first["operation"] == "ingest"
        assert first["created"] is True
        assert first["database_state"]
        assert first["database_state_bytes"] > 0
        assert len(first["database_state_sha256"]) == 64
        assert len(base64.b64decode(first["database_state"])) == first["database_state_bytes"]

        missing_state = client.post("/v1/state/retrieve", json={"text": "Linux kernel"})
        assert missing_state.status_code == 422

        retrieved = client.post(
            "/v1/state/retrieve",
            json={
                "text": "Linux kernel",
                "database_state": first["database_state"],
            },
        )
        assert retrieved.status_code == 200
        episodes = retrieved.json()["retrieval"]["episodes"]
        assert any(item["episode_id"] == first["episode_id"] for item in episodes)


def test_state_ingest_accepts_and_returns_updated_database_state(tmp_path):
    settings = _settings(database_path=tmp_path / "portable-append.sqlite3", namespace="portable-append")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        first = client.post("/v1/state/ingest", json={"text": "Ada studies mathematics."})
        second = client.post(
            "/v1/state/ingest",
            json={
                "text": "Ada also studies computer science.",
                "database_state": first.json()["database_state"],
            },
        )
        assert first.status_code == 200
        assert second.status_code == 200
        assert second.json()["created"] is True
        retrieved = client.post(
            "/v1/state/retrieve",
            json={
                "text": "Ada",
                "database_state": second.json()["database_state"],
                "limit": 10,
            },
        )
        assert retrieved.status_code == 200
        episode_ids = {item["episode_id"] for item in retrieved.json()["retrieval"]["episodes"]}
        assert first.json()["episode_id"] in episode_ids
        assert second.json()["episode_id"] in episode_ids


def test_state_retrieve_rejects_an_empty_sqlite_database(tmp_path):
    settings = _settings(database_path=tmp_path / "portable-empty.sqlite3", namespace="portable-empty")
    empty = sqlite3.connect(":memory:")
    try:
        empty_state = base64.b64encode(empty.serialize()).decode("ascii")
    finally:
        empty.close()

    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        response = client.post(
            "/v1/state/retrieve",
            json={"text": "Anything", "database_state": empty_state},
        )
    assert response.status_code == 409
    assert response.json()["detail"] == {"code": "database_empty"}


def test_state_bc_text_only_ingests_and_returns_database_without_retrieval(tmp_path):
    settings = _settings(database_path=tmp_path / "portable-bc-new.sqlite3", namespace="portable-bc-new")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        response = client.post(
            "/v1/state/bc",
            json={"text": "Alex collects vintage cameras."},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "ingest_only"
    assert payload["stored"] is True
    assert payload["episode_id"]
    assert payload["related"] == []
    assert payload["related_text"] == ""
    assert payload["retrieval"] is None
    assert payload["database_state"]


def test_state_bc_with_database_ingests_then_retrieves_updated_state(tmp_path):
    settings = _settings(database_path=tmp_path / "portable-bc-existing.sqlite3", namespace="portable-bc-existing")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        first = client.post(
            "/v1/state/bc",
            json={"text": "Alex adopted a dog from the shelter."},
        )
        assert first.status_code == 200
        second = client.post(
            "/v1/state/bc",
            json={
                "text": "Alex took the dog for a walk this morning.",
                "database_state": first.json()["database_state"],
            },
        )
    assert second.status_code == 200
    payload = second.json()
    assert payload["mode"] == "ingest_and_retrieve"
    assert payload["stored"] is True
    assert payload["episode_id"] != first.json()["episode_id"]
    related_episodes = {
        item["memory_id"] for item in payload["related"]
        if item["memory_type"] == "episode"
    }
    assert payload["episode_id"] in related_episodes
    assert first.json()["episode_id"] in related_episodes
    assert "[EPISODE]" in payload["related_text"]
    assert payload["database_state"]


def test_persistent_retrieve_rejects_empty_database(tmp_path):
    settings = _settings(database_path=tmp_path / "empty-retrieve.sqlite3", namespace="empty-retrieve")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        response = client.post("/v1/retrieve", json={"query": "Nothing stored yet"})
    assert response.status_code == 409
    assert response.json()["detail"] == {"code": "database_empty"}



def test_state_wrapped_alias_uses_same_text_only_contract(tmp_path):
    settings = _settings(database_path=tmp_path / "wrapped-alias.sqlite3", namespace="wrapped-alias")
    with TestClient(create_app(settings), headers={"X-Memora-API-Key": API_TOKEN}) as client:
        response = client.post(
            "/v1/state/wrapped",
            json={"text": "Ada writes mathematical proofs."},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "ingest_only"
    assert payload["stored"] is True
    assert payload["database_state"]
    assert payload["related"] == []
