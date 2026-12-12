# DEX AI multilingual dataset pipeline

This pipeline prepares text datasets for DEX AI training. It does not download model weights and does not use a pretrained language model.

## Initial language scope

The initial target is 10 languages:
- Indonesian (`id`) and English (`en`) as the two main languages.
- Acehnese (`ace`), Javanese (`jv`), Sundanese (`su`), Minangkabau (`min`), Buginese (`bug`), Balinese (`ban`), Banjarese (`bjn`), and Madurese (`mad`).

**Language-code note:** In the AksaraLLM dataset, `ban` is Balinese and `bjn` is Banjar. The dataset's own language labels are retained in the source configuration. Confirmed regional coverage: Acehnese, Javanese, Sundanese, Minangkabau, Buginese, Balinese, Banjarese, and Madurese.

## Initial source configuration

The starter configuration is `sources.initial.json`:
- Indonesian and English: `wikimedia/wikipedia`, configs `20231101.id` and `20231101.en`.
- Eight regional languages: `AksaraLLM/aksara-bahasa-daerah-v1`, one config per language.

The Wikimedia Wikipedia dataset card lists CC-BY-SA-3.0 and GFDL. The AksaraLLM dataset card lists CC-BY-SA-4.0. Preserve attribution and comply with the applicable share-alike terms; review the original dataset cards and source content before any public/commercial release. Wikipedia text is encyclopedic, not conversational, so this corpus alone will not teach natural chat behavior.

## Notebook smoke test (10 languages)

Open the current notebook from GitHub/Colab: `DEX_AI_Dataset_Smoke_Test.ipynb`. Its version marker is `DEX-DATASET-SMOKE-10-v3`. The v3 test scans up to 20,000 rows per language, removes exact duplicates, rejects short texts and common Wikipedia markup/navigation, and reports rejection reasons. If Colab shows the old 8-language cell, reload the notebook from the GitHub link rather than running the cached copy. Run the install cell, then the test cell, then the download cell. The test creates `dex_ai_dataset_smoke_test_v3.jsonl` and `dex_ai_dataset_smoke_test_v3_summary.json`. The summary reports accepted counts and rejected reasons per language and validates every JSONL line. A language with fewer than 25 accepted unique samples means the test has not passed. The filter is only a first-pass heuristic; manually review language correctness and content quality before training.

## Setup

From the repository root:

```bash
pip install -r training/dataset/requirements.txt
```

## Configure and run

Copy `sources.initial.json` to `sources.json` only after reviewing the source licenses and intended use. Then run:

```bash
python training/dataset/prepare.py --config training/dataset/sources.json --out training/data
```

Each source needs:
- `dataset`: Hugging Face dataset ID
- `config`: optional dataset configuration name
- `split`: dataset split, usually `train`
- `text_column`: column containing text
- `language`: language code used in DEX AI records
- `max_rows`: optional row limit

The pipeline writes:
- `training/data/combined.jsonl`: records with language codes and text
- `training/data/corpus.txt`: plain-text corpus for the current starter trainer
- `training/data/summary.json`: counts per language and source

## Important

The initial configuration is a small capped starting point, not a finished training corpus. Inspect samples, language labels, duplicates, quality, attribution and balance before scaling. The 50-language list remains a future coverage target, not a claim that data has already been collected. The current character-level training script is only a prototype. SentencePiece is included as a dependency for future tokenizer integration; this pipeline does not yet train or apply that tokenizer.


## Two-language verification gate

`sources.core.json` lists candidate corpora for Indonesian and English. They are candidates, not approved final training sources. Check each dataset card, provenance, and source-level rights before use.

From the repository root:

```bash
pip install -r training/dataset/requirements.txt
python training/dataset/validate_core.py --config training/dataset/sources.core.json --out training/data/verified
```

The validator checks text length, word count, URLs, duplicates, and language identity with a dedicated Indonesian/English language detector. It writes `verified.jsonl` and `validation_summary.json`. Passing automated detection is not proof of perfect language quality: manually inspect samples from both languages and verify licenses. Do not use the earlier v3 smoke-test output as a verified training corpus because v3 did not identify the actual language.
