# DEX AI Backend

FastAPI gateway for DEX AI. It is intentionally transparent about what is and is not connected.

## Endpoints

- `GET /` — API and provider status.
- `GET /health` — health check.
- `GET /capabilities` — current language scope and enabled feature flags.
- `GET /web/status` — configured web-search providers (never returns keys).
- `POST /chat` — opt-in web search. Without web search, returns HTTP 503 while the DEX model is not connected.

The current chat endpoint does **not** generate an AI summary. Web mode returns provider information, titles, snippets, and source URLs. General model-backed chat must remain unavailable until a tested DEX checkpoint and inference runtime are integrated.

## Web-search provider order

1. **Firecrawl Search** — primary.
2. **Jina Search** — fallback if Firecrawl is not configured or fails.
3. **DDGS** — last-resort metasearch.

This order is a technical fallback chain, not a guarantee that all services have free quota or are configured.

## Environment variables

- `FIRECRAWL_API_KEY`
- `JINA_API_KEY`
- `DEX_WEB_SEARCH_ENABLED=true`
- `DEX_CORS_ORIGINS=https://your-frontend.onrender.com,http://localhost:3000`

Set real credentials in Render's environment dashboard. Never commit API keys. Use exact frontend origins; wildcard CORS is intentionally rejected.

## Run locally

```bash
python -m pip install -r requirements.txt
uvicorn main:app --reload
```

API docs are available at `/docs` when the server is running.
