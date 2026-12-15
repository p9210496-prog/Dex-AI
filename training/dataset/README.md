# DEX AI dataset pipeline

This pipeline prepares candidate training data for the DEX AI model. It does not download pretrained model weights and does not train the model.

## Current language scope

The current scope is **Indonesian (`id`) and English (`en`) only**. Do not run a 10-language or 50-language target in this stage. Other languages are deferred unless the project owner explicitly changes the scope.

## Recommended Colab workflow

Use `DEX_AI_Dataset_Smoke_Test.ipynb`. The notebook now runs the Tier 1 two-language pipeline:

1. Pulls the latest `main` branch.
2. Installs `training/dataset/requirements.txt`.
3. Runs all dataset regression tests.
4. Runs `tier1_import.py` with `sources.tier1.json`.
5. Validates the output language, source URL, license/revision metadata, privacy field exclusion, and pending rights-review status.
6. Packages the candidate, quarantine, and summary files into a ZIP.

The notebook is a bounded preflight, not the final corpus and not training approval. It should be run from top to bottom in a fresh Colab runtime.

## Run from a terminal

From the repository root:

```bash
python -m pip install -r training/dataset/requirements.txt
python -m unittest discover -s training/dataset -p "test_*.py" -v
python training/dataset/tier1_import.py \
  --config training/dataset/sources.tier1.json \
  --out training/data/tier1_preflight \
  --limit-per-source 10 \
  --max-scan-per-source 20000 \
  --min-chars 120 \
  --min-words 20
```

## Active Tier 1 sources

The active allowlist is `sources.tier1.json`:

- FineWiki Indonesian and English: pretraining candidates; the dataset card declares CC BY-SA 4.0 and GFDL.
- Wikimedia Filtered: Indonesian/English main-namespace text with item-level license and source URL metadata.
- PleIAs Common Corpus: Indonesian/English rows with per-document license and identifier.
- Aya Dataset: Indonesian/English prompt/answer examples.
- Aya Collection language split: separate Indonesian (`indonesian`) and English (`english`) instruction examples under Apache 2.0; kept for instruction fine-tuning, with per-row source metadata preserved.
- OpenAssistant OASST2: reviewed conversation messages reconstructed through parent links.
- Databricks Dolly 15k: English instructions; rows with non-empty context remain held because upstream context attribution is not available in the row schema.

The config deliberately defers sources whose availability or item-level rights/provenance are insufficient. Do not silently substitute a different dataset.

## Output files

The importer writes:

- `pretrain_tier1_candidates.jsonl`
- `chat_tier1_candidates.jsonl`
- `tier1_quarantine.jsonl`
- `tier1_import_summary.json`

Every candidate must preserve its source URL, dataset revision, license basis, and review status. All rows start with `rights_review_status=pending` and `manual_rights_review_required=true`.

## Mandatory checks before training

A successful preflight means only that the bounded importer completed and its output passed structural checks. It does **not** establish legal clearance or dataset quality. Before training, review:

- Exact license terms, attribution and share-alike obligations, including upstream work-level rights.
- Source provenance and revision traceability.
- Indonesian/English correctness, quality, duplicates, spam, templates and contamination.
- Privacy and safety issues.
- Strict blocked-topic exclusion: all matches are quarantined; the tests and notebooks must not contain literal examples of the blocked subject.

Keep `training_approved: false` until these reviews are complete. Do not start training from the preflight sample.

## Legacy v4 files

`smoke_test_v4.py` and `test_smoke_test_v4.py` are retained as historical regression material for the former 10-language experiment. They are **not** the current Colab workflow or the current language target. The current notebook uses `tier1_import.py` and `sources.tier1.json`.
