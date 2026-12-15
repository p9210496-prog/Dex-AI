# DEX AI Training Status — 2026-12-15

## Identity and scope
- Current repository/project name: DEX AI.
- Long-term product vision: DEX AI may grow into Vekora AI; do not rename repository or package identifiers until branding is confirmed.
- Initial supported languages: Indonesian (`id`) and English (`en`) only.
- Model goal: train the language model from random initialization; do not use pretrained model weights or external model APIs as the core model.

## Latest verified dataset preflight
- GitHub Actions live preflight: https://github.com/p9210496-prog/Dex-AI/actions/runs/49480561626
- Regression workflow: https://github.com/p9210496-prog/Dex-AI/actions/runs/49480561699
- Commit tested: `2097dd443e41ce2495c942c1703abbf880bba70a`
- Regression: 82 tests passed.
- Live preflight: all 7 active allowlist sources completed without importer-level source errors.
- Candidate count: 85 total; 25 Indonesian and 60 English.
- Sources with incomplete language quotas: `wikimedia_filtered_id_en` (5 Indonesian, 10 English), `common_corpus_id_en` (10 English, 0 Indonesian), and `oasst2_chat_id_en` (10 English, 0 Indonesian).
- The importer scan-limit off-by-one was fixed. A new regression test verifies a limit of 1 processes exactly 1 row; live preflight now reports 20,000 scanned rows where the cap is 20,000.
- These are bounded preflight candidates only. `training_approved` remains `false`; row-level rights review remains pending. Actual model training has not started.

## Training code readiness
- `training/model.py` is a small decoder-only Transformer whose parameters are initialized randomly.
- Current starter dimensions: 4 layers, 4 attention heads, 128 embedding size, 128-token context.
- `training/train.py` currently uses a temporary character-level tokenizer.
- This is a learning prototype, not a capable production assistant.
- Before meaningful pretraining, add a bilingual subword tokenizer (e.g. SentencePiece), a reviewed corpus builder, validation-loss tracking, checkpoint resume, and an Indonesian/English evaluation set.
- Keep data preparation, base pretraining, and later instruction-tuning as separate stages.

## Additional dataset research (not added to the allowlist)
- FineWeb-2 has an Indonesian Latin-script subset (`ind_Latn`) and an English Latin-script subset. The card reports about 100 million Indonesian documents and 141.70 GB on disk. It provides original page URLs and language metadata, and declares ODC-By 1.0; the card also says use is subject to CommonCrawl Terms of Use and acknowledges possible PII/content issues. The current DEX rights filter requires item-level rights for web-crawl datasets, so do not add it as a training source until that requirement is genuinely met.
- KawiLM/kawi-corpus is published as uint16 token shards tied to its own 32k tokenizer, not raw text. It includes multiple upstreams with differing obligations, including gated code data and CC BY-SA content. Do not feed its token IDs directly into DEX or assume the compilation license clears every upstream.
- NusaX-MT declares CC BY-SA 4.0 and contains human-produced parallel translation data across 12 languages. It may be useful for a later Indonesian-English translation-specific task/evaluation, after review; it is not a general pretraining corpus.
- SEACrowd/identic declares CC BY-NC-SA 3.0. Hold it out of any commercial Vekora model unless rights are separately clarified.

## Dataset source expansion and licensing review — 2026-12-15
- Added two candidate instruction-tuning sources from `CohereLabs/aya_collection_language_split`: Indonesian subset (`indonesian`, `ind`) and English subset (`english`, `eng`), both declared Apache 2.0 by the dataset card. The card reports 4,166,051 Indonesian and 17,838,105 English examples and explicitly permits academic or commercial use. These are prompt-completion/instruction examples, not a replacement for general base-pretraining text.
- Extended import provenance retention to keep Aya's `dataset_name`, `sub_dataset_name`, `task_type`, `template_id`, `language`, `script`, and `split`.
- Added `training/dataset/SOURCE_LICENSE_REVIEW.md` with reviewed commercial-use terms, usage stages, and hold/defer decisions.
- Added research-only/deferred entries: NusaX-MT (CC BY-SA 4.0; translation-specific), Indonesian legislation norm units (CC BY 4.0; legal-domain supplement), FLORES-200 (CC BY-SA 4.0; translation evaluation), UD Indonesian GSD (CC BY-SA 4.0; grammar evaluation), and Mozilla Common Voice Indonesian 28.0 (CC0-1.0 but no speaker identification, voice cloning, or dataset re-hosting/re-sharing).
- Current configured active sources: 9, including the two new Aya Collection language subsets. Additional sources remain deferred pending dedicated adapters or restricted-task handling.
- Latest regression workflow: 83 tests passed (run `49485919692`, commit `6feccfcd917c1e0c280217260ab12f8016c40e00`). An earlier run failed only because the config test's expected active-source set had not been updated; that expectation is now corrected and the latest regression is green. The latest live dataset preflight is still running (run `49485919495`), so the two Aya subsets have not yet been confirmed by a completed live import.
- `training_approved` remains `false`. Candidate imports are not legal clearance and have not been used for model training.

## Strict content exclusion and full regression — 2026-12-15
- A shared strict exclusion function `contains_restricted_content` now gates general text quality, Tier 1 pretraining/chat import, domain classification, and the legacy smoke-test module. It blocks both promotional and neutral/educational mentions of the prohibited wagering subject; it also normalizes Unicode and detects common zero-width/punctuation obfuscation. Generic timetable/booking use of the word "slot" is not blocked on its own.
- Domain classification sends blocked rows to `restricted_topic_quarantine.jsonl`, not to `categorized_candidates.jsonl`.
- Test fixtures use runtime-generated markers rather than storing literal examples. An automated regression test scans all `test_*.py` files and Colab notebooks for blocked literals. Both current and legacy Colab notebooks also validate candidate output through the shared filter.
- Chat examples with original `id` now retain that value as `source_record_id` for provenance traceability.
- Latest verified regression run: **84 tests passed**, run `49488963331`, commit `c2c97ee6f04f7998e41e33254189823f8467f1ee`. Link: https://github.com/p9210496-prog/Dex-AI/actions/runs/49488963331
- Latest completed live preflight with strict filtering: run `49488359174`, commit `91b972b3587f197f14fa013f673fe396ee3d97ff`. All 9 active sources completed; 105 candidate rows were structurally validated. A further 105 Common Corpus rows containing blocked-topic content were quarantined with `restricted_topic_content`. `training_approved` remained `false`. Link: https://github.com/p9210496-prog/Dex-AI/actions/runs/49488359174
- Final live preflight after the source-record-ID and notebook validation adjustments is run `49488963333`; it was still running at the latest check. Do not treat it as complete until its result is inspected.
- These bounded candidates are not yet approved for training. Manual licensing, privacy, quality, attribution and ShareAlike review remains required.

## Next milestones
1. Improve Indonesian/English source coverage with compatible licenses and traceable provenance; balance by token volume rather than just document count.
2. Complete human rights, quality, privacy, safety, deduplication, and contamination review.
3. Build and test a SentencePiece bilingual tokenizer on approved corpus material.
4. Upgrade the training loop and evaluation before starting a small random-initialization experiment.
5. Only later add bilingual instruction tuning, chat serving, and optimized C++ inference components.

## Safety gate
Do not train on the current 85-row preflight sample. Do not weaken the item-level rights requirement to increase counts. A successful importer run is not legal clearance or proof of model quality.
