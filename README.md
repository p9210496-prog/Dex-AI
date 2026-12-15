# DEX AI

DEX AI is an independently trained, general-purpose language-model project. The first language scope is **Indonesian (id) and English (en)**. Its base model is designed to start from random weights; it does not load a pretrained LLM as its core.

> **Current state:** the repository contains a working web-search gateway, a bilingual web interface, a small randomly initialized Transformer, and a guarded dataset/training pipeline. The base model has **not** been pretrained or connected to the chat endpoint yet. This is an engineering foundation, not a production-ready AI assistant.

## What is available now

- **Web interface:** Next.js app with Indonesian/English UI, API status, model status, and source cards.
- **Backend:** FastAPI health/capabilities endpoints and opt-in web search.
- **Search providers:** Firecrawl primary, Jina Search fallback, DDGS last resort. Search results are shown as sources/snippets; the API does not claim to synthesize an AI answer until a model is connected.
- **Dataset pipeline:** bounded imports, source/revision provenance, rights checks, language/quality screening, and quarantine.
- **Content exclusion:** the shared filter rejects the project's prohibited wagering topic from candidate corpora and tests, including common Unicode/spacing obfuscations. Automated filters are not a guarantee against every euphemism or indirect reference; human review is still required.
- **Training:** random-init Transformer, bilingual SentencePiece tokenizer, per-language train/validation loss, balanced language batches, resumable checkpoints, and a fail-closed approved-corpus builder.

## Architecture

```text
frontend/             Next.js bilingual user interface
backend/              FastAPI, health/capabilities, optional web search
training/dataset/     source allowlist, importer, license and quality gates
training/             model, approval-gated corpus builder, tokenizer, trainer
.github/workflows/    backend/frontend, dataset, and model-training checks
```

## Run locally

### Backend

```bash
python -m pip install -r backend/requirements.txt
cd backend
uvicorn main:app --reload
```

The API listens on `http://localhost:8000`. Open `/health` and `/capabilities` to inspect it.

### Frontend

In another terminal:

```bash
cd frontend
npm install
# Set NEXT_PUBLIC_API_URL=http://localhost:8000 in frontend/.env.local
npm run dev
```

Open `http://localhost:3000`.

For Render, `render.yaml` supplies the default service URLs. If the service names or custom domains change, update `NEXT_PUBLIC_API_URL` and `DEX_CORS_ORIGINS` to the exact deployed origins in the Render dashboard.

## Dataset review and training

**Do not train directly on the live-preflight sample.** All imported records begin as pending candidates. A human must verify source rights, license terms, attribution/ShareAlike duties, provenance, privacy, quality, duplication, and safety.

The intended sequence is:

1. Run the bounded source preflight with `training/dataset/tier1_import.py`.
2. Review individual records and source terms; create a reviewed JSONL and a human-reviewed approval manifest.
3. Run `training/build_corpus.py`. It refuses unapproved records and removes stale corpus outputs before a rebuild.
4. Train the bilingual SentencePiece tokenizer with `training/train_tokenizer.py`.
5. Run `training/train.py` to start a small experiment from random initialization.

Start from the [approval manifest template](training/approval_manifest.example.json) and keep it pending until reviewed. See [training/README.md](training/README.md), [dataset README](training/dataset/README.md), and [source license review](training/dataset/SOURCE_LICENSE_REVIEW.md).

## Tests

GitHub Actions checks backend tests, frontend build, dataset regression/live preflight, and the training pipeline. A green test run verifies the checked code paths and configuration only; it does not certify legal clearance, model capability, or production readiness.

## Not yet available

The following features must not be represented as available until implemented and tested: model-backed chat, memory, accounts/authentication, per-user quotas/credits, file analysis, image/voice features, production moderation, model serving, and large-scale inference. DEX Cloud remains a long-term idea, not a deployed service.

## Project direction

DEX AI is the current engineering project. Vekora AI is a possible future product brand; the repository and package names remain DEX AI until a deliberate rename.
