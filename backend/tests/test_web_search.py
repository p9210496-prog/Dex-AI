import pytest
from fastapi.testclient import TestClient

from backend import main


def test_health_and_capabilities_are_explicit():
    with TestClient(main.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        caps = client.get("/capabilities").json()
    assert caps["languages"] == ["id", "en"]
    assert caps["model"]["configured"] is False
    assert caps["capabilities"]["general_chat"] is False
    assert caps["capabilities"]["web_search"] is True


def test_chat_rejects_whitespace_only_message():
    with TestClient(main.app) as client:
        response = client.post("/chat", json={"message": "   ", "web_search": True})
    assert response.status_code == 422


def test_chat_requires_model_or_web_search():
    with TestClient(main.app) as client:
        response = client.post("/chat", json={"message": "Halo", "web_search": False})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "dex_model_not_connected"


def test_chat_returns_search_sources(monkeypatch):
    async def fake_search(query, limit, language):
        assert query == "Find a source"
        assert language == "en"
        return {
            "available": True,
            "provider": "Jina Search",
            "results": [{
                "title": "Verified test source",
                "url": "https://example.com/source",
                "snippet": "A test excerpt",
                "source": "example.com",
                "provider": "Jina Search",
                "date": "",
            }],
            "providers_tried": [
                {"provider": "Firecrawl", "status": "failed", "reason": "quota_or_rate_limit"},
                {"provider": "Jina Search", "status": "success", "reason": "ok"},
            ],
            "reason": None,
        }

    monkeypatch.setattr(main, "search_web", fake_search)
    with TestClient(main.app) as client:
        response = client.post(
            "/chat",
            json={"message": "  Find a source  ", "web_search": True, "language": "en"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["search"]["provider"] == "Jina Search"
    assert body["search"]["results"][0]["url"] == "https://example.com/source"
    assert body["model_configured"] is False
    assert "bukan rangkuman buatan AI" in body["reply"]


def test_cors_does_not_allow_arbitrary_origin():
    with TestClient(main.app) as client:
        allowed = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        denied = client.options(
            "/health",
            headers={
                "Origin": "https://untrusted.invalid",
                "Access-Control-Request-Method": "GET",
            },
        )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert denied.headers.get("access-control-allow-origin") is None
