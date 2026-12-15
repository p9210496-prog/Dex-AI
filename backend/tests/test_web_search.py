import pytest
from fastapi.testclient import TestClient

from backend import main, web_search


@pytest.mark.asyncio
async def test_uses_jina_when_firecrawl_fails(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "test-firecrawl")
    monkeypatch.setenv("JINA_API_KEY", "test-jina")
    monkeypatch.setenv("DEX_WEB_SEARCH_ENABLED", "true")

    async def firecrawl_failure(query, limit, language):
        raise web_search.ProviderError("quota_or_rate_limit")

    async def jina_success(query, limit, language):
        return [{
            "title": "Jina result",
            "url": "https://example.com/jina",
            "snippet": "A test result",
            "source": "example.com",
            "provider": "Jina Search",
            "date": "",
        }]

    monkeypatch.setattr(web_search, "_search_firecrawl", firecrawl_failure)
    monkeypatch.setattr(web_search, "_search_jina", jina_success)
    result = await web_search.search_web("test query", language="en")

    assert result["available"] is True
    assert result["provider"] == "Jina Search"
    assert [item["status"] for item in result["providers_tried"]] == ["failed", "success"]


@pytest.mark.asyncio
async def test_uses_ddgs_when_api_providers_are_not_configured(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    monkeypatch.setenv("DEX_WEB_SEARCH_ENABLED", "true")

    async def ddgs_success(query, limit, language):
        return [{
            "title": "DDGS result",
            "url": "https://example.com/ddgs",
            "snippet": "Last-resort search",
            "source": "example.com",
            "provider": "DDGS",
            "date": "",
        }]

    monkeypatch.setattr(web_search, "_search_ddgs", ddgs_success)
    result = await web_search.search_web("test query")

    assert result["available"] is True
    assert result["provider"] == "DDGS"
    assert result["providers_tried"][0]["reason"] == "not_configured"
    assert result["providers_tried"][1]["reason"] == "not_configured"


@pytest.mark.asyncio
async def test_no_result_when_all_configured_providers_fail(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "test-firecrawl")
    monkeypatch.setenv("JINA_API_KEY", "test-jina")
    monkeypatch.setenv("DEX_WEB_SEARCH_ENABLED", "true")

    async def failure(query, limit, language):
        raise web_search.ProviderError("provider_server_error")

    monkeypatch.setattr(web_search, "_search_firecrawl", failure)
    monkeypatch.setattr(web_search, "_search_jina", failure)
    monkeypatch.setattr(web_search, "_search_ddgs", failure)
    result = await web_search.search_web("test query")

    assert result["available"] is False
    assert result["reason"] == "all_providers_unavailable"
    assert all(item["status"] == "failed" for item in result["providers_tried"])


@pytest.mark.asyncio
async def test_disabled_search_does_not_call_providers(monkeypatch):
    monkeypatch.setenv("DEX_WEB_SEARCH_ENABLED", "false")

    async def should_not_run(*args):
        raise AssertionError("Provider must not be called when search is disabled.")

    monkeypatch.setattr(web_search, "_search_firecrawl", should_not_run)
    result = await web_search.search_web("test query")
    assert result["available"] is False
    assert result["reason"] == "web_search_disabled"


def test_normalizer_rejects_unsafe_duplicate_and_credential_urls():
    rows = [
        {"title": "Bad scheme", "url": "javascript:alert(1)"},
        {"title": "Credential URL", "url": "https://user:pass@example.com/private"},
        {"title": "Good", "url": "https://example.com/a", "description": "Useful"},
        {"title": "Duplicate", "url": "https://example.com/a"},
    ]
    result = web_search._normalize_results(rows, "test", 5)
    assert len(result) == 1
    assert result[0]["title"] == "Good"
    assert result[0]["url"].startswith("https://")


def test_provider_payloads_match_documented_search_schemas():
    firecrawl = web_search._firecrawl_payload("test query", 5, "id")
    assert firecrawl == {
        "query": "test query",
        "limit": 5,
        "sources": ["web"],
        "country": "ID",
        "safe": True,
    }
    jina = web_search._jina_payload("test query")
    assert jina == {"q": "test query", "options": "Default"}


def test_normalizer_enforces_result_limit():
    rows = [{"url": f"https://example.com/{index}", "title": f"Result {index}"} for index in range(10)]
    assert len(web_search._normalize_results(rows, "test", 3)) == 3


def test_health_and_capabilities_are_explicit():
    with TestClient(main.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        caps = client.get("/capabilities").json()
    assert caps["languages"] == ["id", "en"]
    assert caps["model"]["configured"] is False
    assert caps["capabilities"]["general_chat"] is False
    assert caps["capabilities"]["web_search"] is True


def test_model_status_does_not_claim_training_before_a_run():
    with TestClient(main.app) as client:
        status = client.get("/").json()["model"]
    assert status["configured"] is False
    assert status["state"] == "not_connected"
    assert status["initialization"] == "random_weights_not_yet_trained"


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
