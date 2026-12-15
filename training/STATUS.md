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

## Next milestones
1. Improve Indonesian/English source coverage with compatible licenses and traceable provenance; balance by token volume rather than just document count.
2. Complete human rights, quality, privacy, safety, deduplication, and contamination review.
3. Build and test a SentencePiece bilingual tokenizer on approved corpus material.
4. Upgrade the training loop and evaluation before starting a small random-initialization experiment.
5. Only later add bilingual instruction tuning, chat serving, and optimized C++ inference components.

## Safety gate
Do not train on the current 85-row preflight sample. Do not weaken the item-level rights requirement to increase counts. A successful importer run is not legal clearance or proof of model quality.
