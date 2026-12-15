# DEX AI — Current Project Status

Last verified: 2026-12-15

## Product direction

- Current project/repository: DEX AI.
- Long-term product brand idea: Vekora AI; no repository/package rename yet.
- DEX is intended to become a **general-purpose AI assistant**, not only a language-learning tool.
- Initial supported languages: Indonesian (`id`) and English (`en`).
- Core model strategy: decoder-only Transformer initialized from random weights. No pretrained LLM is loaded as the model core.
- C++ is a possible future inference/runtime optimization; the current training system is Python/PyTorch.

## Current repository capabilities

### Frontend
- Next.js bilingual interface with language switching.
- Fetches `/capabilities` and shows API/model/web-search state.
- Displays provider attempt path and source cards for web-search results.
- Does not claim the core model is active.

### Backend
- FastAPI health and capability endpoints.
- Optional web search provider chain: Firecrawl primary, Jina Search fallback, DDGS last resort.
- CORS uses explicit origins via `DEX_CORS_ORIGINS`; wildcard origins are rejected.
- Empty/whitespace messages are rejected.
- Ordinary chat returns HTTP 503 until a tested DEX model runtime is connected.
- Web mode returns sources/snippets only, not an AI-written synthesis.

### Dataset
- 9 Tier 1 active source configurations covering pretraining and instruction data.
- Two Aya Collection subsets (Indonesian and English) have been added for instruction fine-tuning under the dataset card's declared Apache 2.0 terms.
- Source record identifiers, dataset revisions, source URLs, licenses, and language metadata are retained where the source schema provides them.
- Sources with unclear rights, missing document-level rights, non-commercial restrictions, or special adapters remain deferred.

### Content exclusion
- Shared strict wagering-topic exclusion is applied in the quality filter, importer, domain classifier, corpus builder, preflight workflow, and Colab notebooks.
- Domain classifier writes blocked rows to `restricted_topic_quarantine.jsonl`, never to the candidate file.
- Tests dynamically build forbidden-topic markers; the regression suite scans training/backend test files and Colab notebooks for prohibited literal examples.
- Filters catch common Unicode/spacing/punctuation obfuscations but cannot guarantee detection of all euphemisms or indirect references. Manual review still required.

### Training
- Small GPT-like Transformer with random initialization.
- Bilingual SentencePiece tokenizer training script.
- Separate Indonesian/English corpus files and balanced bilingual batches.
- Separate train/validation loss for both languages.
- Atomic, resumable checkpoints with optimizer state and corpus/tokenizer SHA-256 metadata.
- Approval-gated corpus builder requires a human-reviewed source/revision manifest and per-record approval.
- Legacy `prepare.py` and `validate_core.py` paths are disabled because they bypassed the current approval gate.

## Current training readiness

**The model has not been pretrained yet.** No actual DEX model checkpoint or capable conversational runtime is currently connected.

The current model architecture is intentionally small (4 layers, 4 attention heads, 128-dimensional embeddings, context length 128). It is suitable for a pipeline/compute smoke experiment, not for a production general-purpose assistant.

The latest completed live preflight previously inspected:
- 9 active sources completed without importer-level source errors.
- 105 candidate rows were structurally validated (35 Indonesian, 70 English).
- 105 Common Corpus rows containing blocked-topic content were quarantined.
- `training_approved=false`; those candidates are not training-ready and must not be fed directly into the trainer.

## Mandatory conditions before real training

1. Manually review source rights and attribution/ShareAlike obligations.
2. Review privacy, source provenance, language quality, safety, duplicates, and contamination.
3. Generate per-record approvals and a matching human-reviewed source/revision manifest.
4. Build corpus output with `training/build_corpus.py`.
5. Train the tokenizer and run a small random-init smoke experiment.
6. Add a robust Indonesian/English general-task evaluation suite before claiming assistant capability.

## Product features not yet implemented

The following are not available yet: user accounts/authentication, owner account-management controls, per-user credits/quotas, conversation persistence/memory, file analysis, image generation, voice, retrieval, moderation service, model inference serving, and DEX Cloud. Do not advertise these as live features until implemented, tested, and deployed.

## Deployment notes

Render blueprint defines the API and frontend services. Expected default origins are:
- API: `https://dex-ai-api.onrender.com`
- Frontend: `https://dex-ai-website.onrender.com`

If Render assigns different domains or custom domains are used, update:
- Frontend `NEXT_PUBLIC_API_URL`
- Backend `DEX_CORS_ORIGINS`

Real Firecrawl/Jina keys must be added in Render's environment dashboard; they are not committed to GitHub.
