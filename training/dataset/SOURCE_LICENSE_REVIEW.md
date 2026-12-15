# DEX AI — Dataset Source & License Review
Last reviewed: 2026-12-15

This inventory distinguishes dataset-level license declarations from rights in the underlying content. A license label is not, by itself, proof that every source item was lawfully licensed by the dataset publisher. Candidate rows remain unapproved until provenance, rights, privacy, quality, safety, deduplication, and contamination checks are complete.

## Current candidate sources

| Source | License / commercial position | Intended use | Decision and conditions |
|---|---|---|---|
| [Aya Collection language split](https://huggingface.co/datasets/CohereLabs/aya_collection_language_split) | Apache 2.0; the dataset card explicitly says academic or commercial use is allowed. | Indonesian and English instruction fine-tuning (not base pretraining). | Add as candidate sources: `indonesian` (`ind`) and `english` (`eng`). Preserve `dataset_name`, `sub_dataset_name`, `task_type`, `template_id`, `language`, `script`, and `split`. The card describes templated data from 44 datasets, translations of 19 selected datasets into 101 languages, and Aya Dataset. Review sampled rows and source subsets before final approval. |
| [Aya Dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | Apache 2.0. | Multilingual instruction fine-tuning. | Already present in the source configuration. Maintain source/version and record-level metadata; do not confuse instruction tuning with base pretraining. |
| [FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki) | CC BY-SA 4.0 and/or GFDL as declared by the dataset card. Commercial reuse is allowed subject to the applicable license. | General text pretraining candidates. | Already present for Indonesian and English. Preserve page URL, authorship, wiki and revision provenance. Attribution is required; ShareAlike obligations may apply to adapted material. |
| [Wikimedia filtered](https://huggingface.co/datasets/common-pile/wikimedia_filtered) | Varies by source item; use the actual `metadata.license` value, not a blanket assumption. | General text pretraining candidates. | Already present with item-level license and URL fields. Only recognized, traceable item licenses should pass the rights filter. |
| [PleIAs Common Corpus](https://huggingface.co/datasets/PleIAs/common_corpus) | Mixed / item-level license metadata. | General text pretraining candidates. | Already present as a candidate source. Require the row license and source identifier; quarantine missing, ambiguous or incompatible records. |
| [OpenAssistant OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) | Apache 2.0 as declared by its dataset card. | English/Indonesian conversational fine-tuning candidates. | Already present. Preserve complete conversation context and language labels; inspect privacy and conversation quality. |
| [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | CC BY-SA 3.0; commercial use is permitted with attribution and ShareAlike obligations. | English instruction fine-tuning. | Already present. Current importer excludes rows with non-empty context because the copied context's source attribution is not sufficiently traceable. |

## Additional sources researched — not yet active

| Source | License / commercial position | Intended use | Status |
|---|---|---|---|
| [NusaX-MT](https://huggingface.co/datasets/indonlp/NusaX-MT) | CC BY-SA 4.0; commercial reuse allowed with attribution, license link, change indication, and ShareAlike for adapted material. | Translation-specific tuning/evaluation for Indonesian-English and local Indonesian languages. | Deferred: needs a custom CSV adapter and upstream review. Its card says it derives from SmSA online comments/reviews, so retain the upstream provenance and review rights before use. |
| [Indonesian legislation corpus](https://data.mendeley.com/datasets/8wpjvhh7g2/1) | CC BY 4.0; commercial reuse allowed with attribution and change indication. | Narrow legal-language supplement and legal NLP evaluation. | Deferred: 90,588 norm units from 378 official regulations (1945–2024), with page/line provenance. Needs a Mendeley CSV adapter and document-level validation. Not a broad conversational corpus. Source PDFs are not redistributed with the dataset. |
| [FLORES-200](https://github.com/facebookresearch/flores) | CC BY-SA 4.0. Commercial use is permitted subject to attribution and ShareAlike. | Translation evaluation, not broad pretraining. | Evaluation-only; needs a small benchmark adapter and citation. The upstream repository is archived. |
| [UD Indonesian GSD](https://universaldependencies.org/treebanks/id_gsd/) | CC BY-SA 4.0. Commercial use is permitted subject to attribution and ShareAlike. | Indonesian grammar, tagging, and parser evaluation. | Evaluation-only; small news/blog treebank, not general pretraining. |
| [Mozilla Common Voice Indonesian 28.0](https://mozilladatacollective.com/datasets/cmxnw4e4n00dr06mnab5b4b8a) | CC0-1.0, but the dataset has additional usage restrictions. | Future speech recognition (ASR), not text pretraining. | Separate audio pipeline only. Do not identify speakers, clone voices, or re-host/re-share the dataset; access it through Mozilla Data Collective. |

## Sources held out from commercial pretraining

| Source family | Why it is held |
|---|---|
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), Common Crawl-derived web corpora, and similar crawl datasets | Dataset/database license terms do not automatically license each underlying webpage. Common Crawl warns users to assess third-party rights. Require a verifiable per-document license and source URL before import. |
| [OSCAR](https://huggingface.co/datasets/oscar-corpus/OSCAR-2301) | Its project documentation says it does not own the underlying crawled texts; CC0 for packaging/annotations is not a blanket content license. |
| [SEACrowd/identic](https://huggingface.co/datasets/SEACrowd/identic) | CC BY-NC-SA 3.0 is non-commercial; exclude from any commercial DEX/Vekora training path unless separate permission is obtained. |
| OpenStax textbooks carrying CC BY-NC-SA | Non-commercial restriction; do not use for commercial training without separate written permission. |
| Project Gutenberg works without title-by-title status review | Copyright varies by work and jurisdiction. Do not assume every work is public domain in Indonesia. |

## License rules used in this project

- **CC0 / verified public domain:** broad reuse, including commercial use, generally without attribution obligations under the license. Still keep provenance and respect privacy/personality rights and dataset-specific restrictions.
- **Apache 2.0 / MIT:** commercial reuse is generally allowed, subject to the license's notices, attribution/NOTICE, and other applicable conditions.
- **CC BY 4.0:** commercial reuse is allowed, but give appropriate credit, link the license, and indicate modifications.
- **CC BY-SA 3.0 / 4.0:** commercial reuse is allowed, but attribution and ShareAlike obligations apply to adapted material. Do not assume the exact effect on DEX model weights is settled; obtain legal review before distribution of weights or derived datasets.
- **CC BY-NC / CC BY-NC-SA:** not suitable for a commercial product unless separate permission is obtained.
- **ODC-By 1.0:** database-rights licensing is not a blanket license for every copyrighted item contained in a web crawl.

## Content exclusion applied to the corpus pipeline

- The shared quality filter rejects every mention of the project's prohibited wagering topic, even in neutral, explanatory, historical, or educational prose.
- The filter is applied to pretraining text and to the combined prompt/answer text used by chat sources.
- The Tier 1 live-preflight workflow independently checks every candidate output and fails if a blocked-topic row is present.
- Regression tests use runtime-generated markers rather than storing literal examples. The tests also scan test files and notebooks to ensure those literals are not checked into the repository.
- This is a conservative subject-matter exclusion. It is not a guarantee that every indirect euphemism, image, or external linked page can be detected; manual review remains required.

## Required gate before any training

1. Pin a dataset revision and record download date, source URL, record ID, original author/source, language, and exact license.
2. Keep original license/NOTICE and citation data; for ShareAlike material, record how downstream obligations will be met.
3. Quarantine rows without unambiguous rights, source URLs, or provenance; do not weaken the item-level rule for crawled material.
4. Review privacy/PII, safety, quality, duplicates, benchmark contamination, and any source-specific restrictions.
5. Keep pretraining, instruction fine-tuning, and evaluation sets separate.
6. Training approval remains false until the responsible human review is complete.

This file is a technical source inventory, not legal advice or a warranty that a dataset is free of third-party claims.
