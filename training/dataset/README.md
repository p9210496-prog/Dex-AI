# DEX AI dataset pipeline

This pipeline creates **candidate** data for the DEX AI base model and later instruction tuning. It does not download pretrained model weights and does not train a model.

## Language and task scope

The initial base-model scope is **Indonesian (id) and English (en)**. Regional languages and other languages are out of this initial scope.

Keep the training tasks separate:

- **Base pretraining:** general, high-quality text in Indonesian and English.
- **Instruction fine-tuning:** prompt/response and conversation datasets, such as Aya, Aya Collection, OASST2, and eligible Dolly rows.
- **Evaluation:** held-out material used for measuring performance; do not mix evaluation examples into training.

Aya Collection is configured as two instruction-tuning subsets under the declared Apache 2.0 dataset-card terms. It is not a substitute for broad base-pretraining text. Always preserve subset and original record metadata.

## Active source inventory

See `sources.tier1.json` for the live allowlist and `SOURCE_LICENSE_REVIEW.md` for the license/use review. The currently active sources are:

- FineWiki Indonesian and English (CC BY-SA/GFDL; attribution and ShareAlike duties require handling).
- Wikimedia Filtered (item-level license and source URL required).
- PleIAs Common Corpus (per-document license and identifier required).
- Aya Dataset (Apache 2.0; instruction data).
- OpenAssistant OASST2 (Apache 2.0; reviewed conversation trees).
- Databricks Dolly 15k (CC BY-SA 3.0; rows with non-empty context are held because the copied context lacks adequate source attribution).
- Aya Collection Indonesian and English subsets (Apache 2.0; instruction data).

Other researched sources remain deferred or evaluation-only until a suitable adapter and review are in place. Sources derived from web crawls remain subject to item-level rights requirements. Never weaken the license gate just to increase row counts.

## Candidate preflight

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

The importer writes pretraining candidates, chat candidates, quarantine rows, and a summary. All rows begin with `rights_review_status=pending` and `manual_rights_review_required=true`. A successful import is not legal clearance or a training approval.

## Content exclusion

The shared filter is applied during general-text screening, pretraining and chat imports, domain classification, corpus construction, and preflight validation. It quarantines the prohibited wagering subject regardless of whether the text is promotional, neutral, or educational. It handles Unicode normalization, zero-width characters, and common spacing/punctuation obfuscation. Generic timetable/booking uses of the word "slot" are not blocked by themselves.

Regression tests construct prohibited markers at runtime rather than checking literal sample text into the repository. A test scans test files and training notebooks to verify those literal examples are absent. This is a strong exclusion measure, not a guarantee against every indirect reference or unknown euphemism. Human sample review remains required.

## From candidates to an approved corpus

Never use the preflight JSONL directly as training data.

1. Manually review the actual source items and licensing obligations (including attribution, NOTICE, ShareAlike, upstream rights, privacy, quality, deduplication, and contamination).
2. Produce a reviewed JSONL where every record has `rights_review_status=approved`, `manual_rights_review_required=false`, its original `source_record_id`, exact `dataset_revision`, source URL, and license metadata.
3. Start from `training/approval_manifest.example.json`. Produce a human-reviewed approval manifest listing each allowed `source_id`, exact 40-character dataset revision, exact canonical license set, reviewer, review date, and approved rights status. The exact per-record license must be included in that source's approved license list.
4. Build the corpus using `training/build_corpus.py`. The builder fails closed if a source revision or record license differs from the manifest, and removes stale output corpora before validation, so a failed rebuild cannot leave old corpus files appearing current.
5. Train the SentencePiece tokenizer and model using the instructions in `training/README.md`.

## Disabled legacy paths

`prepare.py` and `validate_core.py` are intentionally disabled because their former direct-download paths did not enforce the current approval manifest and strict review pipeline. Use only the Tier 1 importer plus the approval-gated corpus builder.

The former 10-language v4 scripts are retained only as historical regression code. They are not the current supported language scope.
