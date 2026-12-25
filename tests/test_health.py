from fastapi.testclient import TestClient

from app.main import app


def test_liveness():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "tomato-ai-platform"}


async def test_redis_feature_probe_passes_on_real_redis(client):
    resp = await client.get("/health/redis-features")
    body = resp.json()
    assert resp.status_code == 200, body
    assert body["all_ok"] is True
    assert body["streams_consumer_group"]["detail"] == "read 1 entry"
