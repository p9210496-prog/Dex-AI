# DEX AI Backend

FastAPI service for DEX AI.

## Web search

The chat endpoint supports optional web search using this provider order:

1. **Firecrawl Search** — primary provider.
2. **Jina Search** — fallback when Firecrawl is not configured or fails.
3. **DDGS** — last-resort metasearch library.

Provider credentials are read from environment variables:

- `FIRECRAWL_API_KEY`
- `JINA_API_KEY`
- `DEX_WEB_SEARCH_ENABLED=true` (set to `false` to disable web search)

Never put real keys in this repository. Add them as environment variables in Render.

### API

- `GET /web/status` — reports which providers are configured (never returns keys).
- `POST /chat` — accepts `message`, optional `web_search` and `language` (`id` or `en`).

Example request:

```json
{
  "message": "Apa perkembangan terbaru teknologi baterai?",
  "web_search": true,
  "language": "id"
}
```

The response includes the selected provider, fallback attempts, and source URLs.
The current DEX project has not connected its own language model yet. When web search
is enabled, the backend returns search snippets and source links but does not claim
to produce an AI-written synthesis. The web-search layer can later pass verified
source content into DEX's own model.

Jina Reader is a separate URL-reading tool, not the search fallback itself. It can
be added as an on-demand page-reading step after the basic search path is validated.
Jina DeepSearch is a separate research mode and is not part of this first integration.

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Health check: `/health`
