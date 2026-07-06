from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint() -> None:
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_small_talk_query_skips_pipeline() -> None:
    response = TestClient(app).post("/query", json={"question": "hello"})

    assert response.status_code == 200
    payload = response.json()
    assert "RBI/NBFC" in payload["answer"]
    assert payload["citations"] == []
    assert payload["verification"] is None
    assert payload["latency_ms"]["routed_small_talk"] == 1.0
