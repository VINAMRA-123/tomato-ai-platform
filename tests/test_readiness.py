from fastapi.testclient import TestClient

from app.main import app
from app.api.routes import health


client = TestClient(app)


def test_readiness_when_all_dependencies_are_healthy(monkeypatch):
    async def mock_database():
        return True

    async def mock_redis():
        return True

    monkeypatch.setattr(health, "check_database", mock_database)
    monkeypatch.setattr(health, "check_redis", mock_redis)

    response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {
            "postgresql": True,
            "redis": True,
        },
    }


def test_readiness_when_database_is_unavailable(monkeypatch):
    async def mock_database():
        raise ConnectionError("Database unavailable")

    async def mock_redis():
        return True

    monkeypatch.setattr(health, "check_database", mock_database)
    monkeypatch.setattr(health, "check_redis", mock_redis)

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["checks"]["postgresql"] is False
    assert response.json()["checks"]["redis"] is True
