# DEX AI — Current Project Status

Last verified: 2026-12-16

## Product direction

- Current project/repository: DEX AI.
- Long-term product brand idea: Vekora AI; no repository/package rename yet.
- DEX is intended to become a **general-purpose AI assistant**, not only a language-learning tool.
- Initial supported languages: Indonesian (`id`) and English (`en`).
- Core model strategy: decoder-only Transformer initialized from random weights. No pretrained LLM is loaded as the model core.
- Training uses Python/PyTorch. C++ may later optimize inference/runtime components.

## Current repository capabilities

### Frontend
- Next.js bilingual interface with language switching.
- Reads backend capability flags and shows API/model/web-search state.
- Displays provider fallback trail and source cards.
- Explicitly states that the DEX model is not yet connected.

### Backend
- FastAPI health, capabilities, and optional web-search endpoints.
- Provider order: Firecrawl primary, Jina Search fallback, DDGS last resort.
- Provider request payloads follow documented schemas; unsafe and duplicate URLs are filtered.
- CORS requires explicit origins through `DEX_CORS_ORIGINS`; wildcard origins are rejected.
- Empty/whitespace-only messages are rejected.
- Ordinary chat returns HTTP 503 until a tested DEX model runtime is connected.
- Web-search mode returns sources/snippets only, not an AI-written synthesis.

### Dataset and rights
- 9 Tier 1 active source configurations across pretraining and instruction data.
- Aya Collection Indonesian and English subsets are configured for instruction fine-tuning under their dataset card's declared Apache 2.0 terms.
- Candidate records preserve source identifiers, revisions, URLs, licenses, source metadata, and language labels where available.
- Web-crawl records still require per-item rights metadata; sources with unclear rights, non-commercial restrictions, or missing adapters remain deferred.
- `training/approval_manifest.example.json` is a **pending template**, not an approval. It requires a human reviewer to replace placeholders with exact pinned 40-character revisions and exact allowed license lists.
- The corpus builder now binds each source to its approved immutable revision and exact reviewed license set. Record licenses outside that source's approved list are rejected.
- A build fails closed if any record is unapproved, untraceable, duplicated, low-quality, or outside the supported languages. Stale corpus files are removed before a rebuild. The output summary contains hashes for the approval manifest and corpus files.
- The trainer verifies the exact manifest and corpus hashes before the first training step.

### Content exclusion
- Shared strict content exclusion is applied in the quality filter, Tier 1 importer, domain classifier, corpus builder, live preflight, and Colab notebooks.
- The shared rule quarantines the prohibited wagering topic regardless of promotional or educational wording; common Unicode, zero-width, spacing, and punctuation obfuscations are covered.
- Domain classification writes rejected records to `restricted_topic_quarantine.jsonl`, never to the candidate output.
- Test suites now use policy mocks rather than creating blocked-topic sample text at runtime.
- A separate final source audit scanned 11 test files/notebooks and found **0 literal matches** for the banned topic terms. Unit tests use policy mocks rather than generating prohibited sample text.
- These controls cannot guarantee detection of every euphemism or indirect reference; human sample review remains required.

## Verified automated checks

- Dataset regression: **83 tests passed**, run [49493742630](https://github.com/p9210496-prog/Dex-AI/actions/runs/49493742630).
- Training pipeline: **18 tests passed** in latest run [49713897308](https://github.com/p9210496-prog/Dex-AI/actions/runs/49713897308), including approval gates, hash/revision checks, model forward/backward, generation, bilingual sampling, and training-mode restoration.
- Latest backend tests: **13 passed** and frontend production build passed in run [49713861304](https://github.com/p9210496-prog/Dex-AI/actions/runs/49713861304).
- Latest completed strict live preflight: run [49492592254](https://github.com/p9210496-prog/Dex-AI/actions/runs/49492592254). All 9 active sources completed. It produced 105 structurally validated candidates (35 Indonesian, 70 English). A further 105 Common Corpus rows were quarantined for the blocked topic. The run kept `training_approved=false`.
- Follow-up live preflight after the test-fixture wording cleanup completed successfully: [49493742495](https://github.com/p9210496-prog/Dex-AI/actions/runs/49493742495). All 9 sources completed; 105 candidates passed structural validation, 105 restricted-topic rows were quarantined, and `training_approved=false`.

## Final consistency correction — 2026-12-15
- Backend model status now reports `random_weights_not_yet_trained` rather than implying that a training run is already in progress. This matches the actual project state.
- Latest training pipeline CI: 16/16 tests passed (run 49494498165).
- Latest backend/frontend CI: backend 12 tests passed and frontend production build succeeded (run 49494248919).
- Latest strict dataset preflight: all 9 configured sources completed; 105 candidates validated, 105 blocked-topic rows quarantined, and training approval remained false (run 49493742495).

## Model and training readiness

**The base model has not been pretrained.** There is no trained DEX checkpoint and no model inference runtime connected to chat.

The current starter is a small randomly initialized Transformer (4 layers, 4 heads, 128-dimensional embeddings, 128-token context). It is useful for engineering experiments, not a production general-purpose assistant.

The trainer is now guarded and tested, but a real training run still requires:
1. Human review of source rights, exact licenses, upstream terms, attribution/NOTICE, and ShareAlike obligations.
2. Human review of privacy, source provenance, language quality, safety, duplicates, and evaluation contamination.
3. A reviewed JSONL with per-record approval metadata and a matching completed approval manifest.
4. A successful approved-corpus build and bilingual SentencePiece tokenizer.
5. A GPU training run, validation, and general-task evaluation before connecting a model-serving endpoint.

The current 105-row live-preflight sample is not a training corpus and must not be used for model pretraining.

## Product features not yet implemented

Not currently available: user accounts/authentication, owner account-management controls, per-user credits/quotas, persistent conversation memory, file analysis, image generation, voice, retrieval, production moderation service, model inference serving, and DEX Cloud. Do not advertise these as live features until implemented, tested, and deployed.

## Deployment

- `render.yaml` now defines backend and frontend Render services, default URLs, API CORS origin, and secret key names.
- A read-only Render workspace check returned **no web services**, so the blueprint has not yet been deployed there.
- Add real Firecrawl/Jina credentials in the Render dashboard; no API keys are committed to GitHub.
- If Render assigns different domains or custom domains are used, update frontend `NEXT_PUBLIC_API_URL` and backend `DEX_CORS_ORIGINS`.


## Final bilingual training readiness audit — 2026-12-16

- Downloaded and inspected the complete artifact from preflight run [49493742495](https://github.com/p9210496-prog/Dex-AI/actions/runs/49493742495).
- The artifact contains **45 pretraining candidates** (15 Indonesian, 30 English) and **60 instruction/chat candidates** (20 Indonesian, 40 English). These counts come from a deliberately bounded sample of 10 accepted rows per source, not a complete training corpus.
- Every one of the 105 candidate rows still has `rights_review_status=pending` and `manual_rights_review_required=true`. No reviewed JSONL, approved manifest, approved corpus files, bilingual tokenizer, or trained checkpoint is present in the repository.
- The import report independently quarantined 105 restricted-topic rows and reported `training_approved=false`. The quarantined rows are not included in the candidate corpus.
- The English/Indonesian Aya Collection is declared Apache 2.0 by its dataset card, but it is instruction-style data assembled from multiple underlying sources; it is suitable to investigate for supervised fine-tuning, not a substitute for a large general-text base-pretraining corpus. Source review and exact revision pinning remain required.
- FineWiki is declared CC BY-SA 4.0 and GFDL. Its share-alike and attribution obligations need a deliberate legal/distribution decision before using it for a commercial model release.
- **No actual model training was started.** The trainer correctly refuses to run without a human-approved corpus bundle containing both languages and matching hashes. Do not flip approval flags or mark candidates reviewed just to force training.
- Latest CI verification: training pipeline **18/18 passed** ([49713897308](https://github.com/p9210496-prog/Dex-AI/actions/runs/49713897308)); backend **13 passed** and frontend build succeeded ([49713861304](https://github.com/p9210496-prog/Dex-AI/actions/runs/49713861304)).

## Final scope statement

The repository and engineering pipeline have been updated and tested, but DEX AI is **not yet a completed or production-ready AI assistant**. The remaining critical milestone is the human-approved bilingual corpus followed by actual random-initialization pretraining, evaluation, model serving, and deployment.
