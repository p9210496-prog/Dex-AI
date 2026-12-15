"""Multi-provider web search for DEX AI.

Provider order:
1. Firecrawl Search (primary)
2. Jina Search (fallback)
3. DDGS (best-effort last resort)

Provider credentials are read only from environment variables. Search results are
returned with their source URLs; this module does not generate an AI summary.
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
from typing import Any
from urllib.parse import urlparse

import httpx


FIRECRAWL_URL = "https://api.firecrawl.dev/v2/search"
JINA_SEARCH_URL = "https://s.jina.ai/search"
MAX_QUERY_LENGTH = 500
DEFAULT_TIMEOUT = 18.0


class ProviderError(Exception):
    """A provider failed without exposing credentials or response bodies."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _safe_reason(status_code: int | None = None) -> str:
    if status_code in {402, 429}:
        return "quota_or_rate_limit"
    if status_code in {408, 504}:
        return "provider_timeout"
    if status_code in {401, 403}:
        return "authentication_or_permission_error"
    if status_code is not None and status_code >= 500:
        return "provider_server_error"
    if status_code is not None:
        return "provider_request_error"
    return "network_or_timeout_error"


def _firecrawl_payload(query: str, limit: int, language: str) -> dict[str, Any]:
    return {
        "query": query,
        "limit": limit,
        "sources": ["web"],
        "country": "ID" if language == "id" else "US",
        "safe": True,
    }


def _jina_payload(query: str) -> dict[str, str]:
    # Documented Jina Search POST schema: q + options.
    return {"q": query, "options": "Default"}


def _normalize_results(items: Any, provider: str, limit: int) -> list[dict[str, str]]:
    if not isinstance(items, list):
        return []

    normalized: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for item in items:
        if not isinstance(item, dict):
            continue

        url = str(item.get("url") or item.get("href") or item.get("link") or "").strip()
        parsed = urlparse(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or len(url) > 2048
            or url in seen_urls
        ):
            continue

        title = str(item.get("title") or item.get("name") or "Sumber web").strip()
        snippet_value = (
            item.get("description")
            or item.get("snippet")
            or item.get("body")
            or item.get("content")
            or item.get("markdown")
            or ""
        )
        if isinstance(snippet_value, list):
            snippet_value = " ".join(str(part) for part in snippet_value)
        snippet = " ".join(str(snippet_value).split())

        normalized.append(
            {
                "title": title[:240] or "Sumber web",
                "url": url,
                "snippet": snippet[:900],
                "source": parsed.netloc.lower(),
                "provider": provider,
                "date": str(item.get("date") or item.get("published_date") or "")[:80],
            }
        )
        seen_urls.add(url)

        if len(normalized) >= limit:
            break

    return normalized


async def _search_firecrawl(query: str, limit: int, language: str) -> list[dict[str, str]]:
    api_key = os.getenv("FIRECRAWL_API_KEY", "").strip()
    if not api_key:
        raise ProviderError("not_configured")

    payload = _firecrawl_payload(query, limit, language)
    try:
        async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as client:
            response = await client.post(
                FIRECRAWL_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                json=payload,
            )
        if response.is_error:
            raise ProviderError(_safe_reason(response.status_code))
        body = response.json()
    except ProviderError:
        raise
    except httpx.HTTPError as exc:
        raise ProviderError("network_or_timeout_error") from exc
    except ValueError as exc:
        raise ProviderError("invalid_provider_response") from exc

    if not isinstance(body, dict) or body.get("success") is False:
        raise ProviderError("provider_returned_no_success")

    data = body.get("data") or {}
    items = data.get("web", []) if isinstance(data, dict) else []
    results = _normalize_results(items, "Firecrawl", limit)
    if not results:
        raise ProviderError("no_results")
    return results


async def _search_jina(query: str, limit: int, language: str) -> list[dict[str, str]]:
    api_key = os.getenv("JINA_API_KEY", "").strip()
    if not api_key:
        raise ProviderError("not_configured")

    payload = _jina_payload(query)
    try:
        async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as client:
            response = await client.post(
                JINA_SEARCH_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                json=payload,
            )
        if response.is_error:
            raise ProviderError(_safe_reason(response.status_code))
        body = response.json()
    except ProviderError:
        raise
    except httpx.HTTPError as exc:
        raise ProviderError("network_or_timeout_error") from exc
    except ValueError as exc:
        raise ProviderError("invalid_provider_response") from exc

    if not isinstance(body, dict):
        raise ProviderError("invalid_provider_response")

    data = body.get("data", [])
    if isinstance(data, dict):
        items = data.get("results") or data.get("items") or []
    else:
        items = data
    results = _normalize_results(items, "Jina Search", limit)
    if not results:
        raise ProviderError("no_results")
    return results


async def _search_ddgs(query: str, limit: int, language: str) -> list[dict[str, str]]:
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise ProviderError("dependency_missing") from exc

    region = "id-id" if language == "id" else "us-en"
    try:
        raw_results = await asyncio.to_thread(
            lambda: DDGS(timeout=12).text(
                query,
                region=region,
                safesearch="moderate",
                max_results=limit,
                backend="auto",
            )
        )
    except Exception as exc:
        # Do not return provider exception text to the user; it can contain URLs
        # or other implementation details and is not needed for fallback logic.
        raise ProviderError("network_or_provider_error") from exc

    results = _normalize_results(raw_results, "DDGS", limit)
    if not results:
        raise ProviderError("no_results")
    return results


def get_web_search_status() -> dict[str, Any]:
    return {
        "enabled": _env_enabled("DEX_WEB_SEARCH_ENABLED", True),
        "providers": [
            {
                "name": "Firecrawl",
                "role": "primary",
                "configured": bool(os.getenv("FIRECRAWL_API_KEY", "").strip()),
            },
            {
                "name": "Jina Search",
                "role": "fallback",
                "configured": bool(os.getenv("JINA_API_KEY", "").strip()),
            },
            {
                "name": "DDGS",
                "role": "last_resort",
                "configured": importlib.util.find_spec("ddgs") is not None,
            },
        ],
    }


async def search_web(query: str, limit: int = 5, language: str = "id") -> dict[str, Any]:
    """Try search providers in order and report the provider path transparently."""
    clean_query = " ".join(query.split())
    if not clean_query:
        return {
            "available": False,
            "provider": None,
            "results": [],
            "providers_tried": [],
            "reason": "empty_query",
        }
    if len(clean_query) > MAX_QUERY_LENGTH:
        clean_query = clean_query[:MAX_QUERY_LENGTH]
    if language not in {"id", "en"}:
        language = "id"

    if not _env_enabled("DEX_WEB_SEARCH_ENABLED", True):
        return {
            "available": False,
            "provider": None,
            "results": [],
            "providers_tried": [],
            "reason": "web_search_disabled",
        }

    bounded_limit = max(1, min(int(limit), 8))
    providers = [
        ("Firecrawl", _search_firecrawl, bool(os.getenv("FIRECRAWL_API_KEY", "").strip())),
        ("Jina Search", _search_jina, bool(os.getenv("JINA_API_KEY", "").strip())),
        ("DDGS", _search_ddgs, importlib.util.find_spec("ddgs") is not None),
    ]
    attempts: list[dict[str, str]] = []

    for name, search_function, configured in providers:
        if not configured:
            attempts.append({"provider": name, "status": "skipped", "reason": "not_configured"})
            continue
        try:
            results = await search_function(clean_query, bounded_limit, language)
            attempts.append({"provider": name, "status": "success", "reason": "ok"})
            return {
                "available": True,
                "provider": name,
                "results": results,
                "providers_tried": attempts,
                "reason": None,
            }
        except ProviderError as exc:
            attempts.append({"provider": name, "status": "failed", "reason": exc.reason})
        except Exception:
            attempts.append({"provider": name, "status": "failed", "reason": "unexpected_provider_error"})

    return {
        "available": False,
        "provider": None,
        "results": [],
        "providers_tried": attempts,
        "reason": "all_providers_unavailable",
    }
