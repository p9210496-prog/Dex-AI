import pytest

from backend import web_search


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


def test_normalizer_rejects_unsafe_and_duplicate_urls():
    rows = [
        {"title": "Bad", "url": "javascript:alert(1)"},
        {"title": "Good", "url": "https://example.com/a", "description": "Useful"},
        {"title": "Duplicate", "url": "https://example.com/a"},
    ]

    result = web_search._normalize_results(rows, "test", 5)

    assert len(result) == 1
    assert result[0]["title"] == "Good"
    assert result[0]["url"].startswith("https://")



def test_chat_returns_search_sources(monkeypatch):
    from fastapi.testclient import TestClient
    from backend import main

    async def fake_search(query, limit, language):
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
            json={"message": "Find a source", "web_search": True, "language": "en"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["search"]["provider"] == "Jina Search"
    assert body["search"]["results"][0]["url"] == "https://example.com/source"
    assert "belum diaktifkan" in body["reply"]
