# DEX AI multilingual dataset pipeline

This pipeline prepares text datasets for DEX AI training. It does not download model weights and does not use a pretrained language model.

## Initial language scope

The initial target is 10 languages:
- Indonesian (id) and English (en) as the two main languages.
- Acehnese (ace), Javanese (jv), Sundanese (su), Minangkabau (min), Buginese (bug), Balinese (ban), Banjarese (bjn), and Madurese (mad).

**Language-code note:** In the AksaraLLM dataset, ban is Balinese and bjn is Banjar. Preserve the dataset's own labels. Confirmed regional coverage: Acehnese, Javanese, Sundanese, Minangkabau, Buginese, Balinese, Banjarese, and Madurese.

## Initial source configuration

The starter configuration is sources.initial.json:
- Indonesian and English: wikimedia/wikipedia, configs 20231101.id and 20231101.en.
- Eight regional languages: AksaraLLM/aksara-bahasa-daerah-v1, one config per language.

The Wikimedia Wikipedia dataset card lists CC-BY-SA-3.0 and GFDL. The AksaraLLM dataset card lists CC-BY-SA-4.0. Preserve attribution and comply with applicable share-alike terms; review original dataset cards and source content before public/commercial release. Wikipedia text is encyclopedic, not conversational, so this corpus alone will not teach natural chat behavior.

## Two-language verification gate

sources.core.json lists candidate corpora for Indonesian and English. They are candidates, not approved final training sources. Check each dataset card, provenance, and source-level rights before use.

From the repository root:

\`\`\`bash
pip install -r training/dataset/requirements.txt
python training/dataset/validate_core.py --config training/dataset/sources.core.json --out training/data/verified
\`\`\`

The validator checks length, word count, URLs, exact duplicates, and language identity. It writes verified.jsonl and validation_summary.json. Language detection is a heuristic, not a quality or licensing guarantee.

## Quality screening and quarantine (required)

Run this only after the verification step:

\`\`\`bash
python training/dataset/quality_filter.py --input training/data/verified/verified.jsonl --out training/data/quality
python -m unittest discover -s training/dataset -p 'test_quality_filter.py'
\`\`\`

Outputs:
- training/data/quality/candidates.jsonl: rows that pass the conservative automatic checks.
- training/data/quality/quarantine.jsonl: rows flagged for review, with explicit reasons.
- training/data/quality/quality_summary.json: counts and warnings.

The filter flags likely commercial gambling promotions only when gambling terms and commercial/CTA terms appear together. Educational discussion is not automatically rejected by that rule. It also flags URLs, possible contact details, SEO/navigation artifacts, short text, repetition, and duplicates. It never deletes input data. A candidate is NOT approved for training until a human reviews samples, verifies language and source-level licensing/provenance, and completes privacy/safety checks. Read quarantine samples before changing any rule thresholds.

## Initial language smoke test

DEX_AI_Dataset_Smoke_Test.ipynb is a separate 10-language source-availability test. Its results are not a final training corpus. Manually review language correctness and quality before training.

## Training readiness

Do not train yet merely because automated validation passed. The current character-level trainer is a prototype. Before a real multilingual training run, the project still needs a reviewed/licensed corpus, SentencePiece tokenizer training and integration, model/data configuration validation, a reproducible train/validation split, checkpoint/resume tests, and evaluation tests. The model is initialized from random weights; no pretrained model weights are used.

## Reproducible 10-language smoke test v4

Run `DEX_AI_Dataset_Smoke_Test.ipynb` from top to bottom in Google Colab. The notebook first installs the bounded dependencies, then runs regression tests before any dataset streaming. The implementation is in `smoke_test_v4.py`; the regression suite is `test_smoke_test_v4.py`.

The two Hugging Face repositories are pinned to immutable commit revisions recorded in the script. The script checks the repository SHA and the declared dataset-card license metadata before streaming. It samples 25 unique records per language from at most 20,000 scanned rows per language using deterministic reservoir sampling (seed 20261213). It writes `samples.jsonl`, `quarantine.jsonl`, `manual_review.csv`, and `summary.json`. Email and phone details detected in rejected rows are redacted from quarantine previews.

A smoke-test pass only means that all ten sample quotas, pinned-source metadata checks, and output validations passed. Indonesian and English are checked with Lingua; regional-language samples remain subject to manual language review. All 250 selected samples start in `PENDING` status. A card-level license label does not prove that every upstream item is cleared. Attribution, share-alike, provenance, privacy, safety, and intended-use review are mandatory. The script always sets `training_approved: false`; do not train from these smoke-test outputs.

## Per-document rights filtering (required before quality filtering)

Run the rights gate before `quality_filter.py`. It reads the item-level `license` field, retains the original source URL and metadata, and quarantines unknown/ambiguous licenses, missing source URLs, and web-crawl sources whose underlying page rights have not been independently cleared. A repository card or packaging license is never treated as an item-level content license.

Example for a strict no-attribution corpus:
```bash
python training/dataset/license_filter.py --input training/data/verified/verified.jsonl --out training/data/licensing --policy pd_cc0
```

Then run the existing quality filter on the rights-eligible output:
```bash
python training/dataset/quality_filter.py --input training/data/licensing/rights_eligible.jsonl --out training/data/quality
python -m unittest discover -s training/dataset -p 'test_license_filter.py'
```

Available rights policies:
- `pd_cc0`: Public Domain and CC0 only (default).
- `attribution`: Public Domain, CC0, CC BY, MIT, and Licence Ouverte; excludes share-alike.
- `sharealike`: recognized open licenses including CC BY-SA/GFDL; separate review and compliance required.
- `all_recognized`: all recognized categories; not a blanket legal approval.

**Important:** mOSCAR, C4/mC4, FineWeb-2, and HPLT are treated as web-crawl sources by default and quarantined until underlying content rights are independently verified. A CC0 packaging label does not clear crawled page content. Common Corpus and Common Pile Wikimedia must provide item-level `license` and `source_url` fields to pass this gate. Preserve license, source URL, dataset ID, and revision through every transformation. Rights-eligible means only eligible for the next quality-review stage; `training_approved` remains false.

## Official Tier 1 source set (Indonesian + English)

Use `sources.tier1.json` as the approved source inventory for the new two-language import. The older `sources.core.json` is retained for historical validation and is not the Tier 1 allowlist.

### Sources currently enabled

- `HuggingFaceFW/finewiki`: configs `id` and `en`; text field `text`, original article URL in `url`; the dataset card declares CC BY-SA 4.0 and GFDL.
- `common-pile/wikimedia_filtered`: `default/train`; text in `text`, item license and original page URL nested in `metadata.license` and `metadata.url`. The language is detected as Indonesian or English. Only namespace `0` (main content) is accepted; author, wiki, provenance, namespace, and license metadata are retained for attribution.
- `PleIAs/common_corpus`: `default/train`; fields include `identifier`, `license`, `language`, and `text`; only Indonesian/English rows with a recognized per-document license and a usable original URL/identifier can pass.
- `CohereLabs/aya_dataset`: `default/train`; prompt/answer fields are `inputs` and `targets`, language code is `language_code` (`ind`/`eng`); Apache 2.0 dataset-card basis.
- `OpenAssistant/oasst2`: `default/train`; messages are linked by `parent_id`/`message_id`, using `role`, `lang`, and `text`; non-deleted, reviewed messages and rank-0 assistant responses are preferred; Apache 2.0 dataset-card basis.
- `databricks/databricks-dolly-15k`: `default/train`; fields `instruction`, `context`, `response`; English; CC BY-SA 3.0 dataset-card basis. Rows with non-empty `context` are held because the official card says some context passages were copied from Wikipedia and the row schema lacks original article URLs.

Dataset-card license declarations are recorded as such and are not mislabeled as item-level license metadata. Every candidate carries `rights_review_status=pending` and `manual_rights_review_required=true`. Dataset-card license declarations are not relabeled as item-level evidence. A successful import is not legal clearance, and no candidate may be fed into training before the separate rights, attribution/share-alike, privacy, quality, and safety review is completed.

### Sources deliberately deferred

- `wikimedia/wikisource` configs `20231201.id` and `20231201.en`: held because the row schema exposes only `id`, `url`, `title`, and `text`, with no per-work rights field. The live sample contained poems and song lyrics. Dataset-level CC BY-SA/GFDL labels are not enough to determine each underlying work's status for commercial use.
- `wikimedia/wikibooks` (`20231101.id`): the Hugging Face dataset API did not expose this dataset during verification (reported not found or inaccessible). It is not silently replaced by a different source.
- `common-pile/comma_v0.1_training_dataset`: the current viewer showed a `text`-only record schema and the card warned of missing/empty YAML metadata. It remains on hold until a per-document license and provenance manifest can be verified.
- `https://dumps.wikimedia.org/idwiki/`: official raw XML dump, deferred until a separate timestamped XML importer preserves per-page source and license metadata.

### Preflight import (small bounded sample only)

Run the tests first:

```bash
python -m unittest discover -s training/dataset -p "test_*.py" -v
```

Then run a small streamed import:

```bash
python training/dataset/tier1_import.py --config training/dataset/sources.tier1.json --out training/data/tier1_preflight --limit-per-source 25 --max-scan-per-source 10000
```

The importer resolves each dataset's current Hugging Face commit SHA before streaming and records that immutable revision in each output row. It writes:
- `pretrain_tier1_candidates.jsonl`
- `chat_tier1_candidates.jsonl`
- `tier1_quarantine.jsonl`
- `tier1_import_summary.json`

The importer uses conservative language/quality checks, exact duplicate fingerprints, and a gambling-promotion rule requiring gambling language plus a commercial call-to-action. Educational or neutral discussion is not rejected solely for mentioning gambling. This is a screening pass, not a guarantee that every spam variant is detected.

The default output status is always candidate/quarantine; `training_approved` remains `false`. Do not start training until candidate samples, source provenance, licenses, share-alike attribution, privacy, and safety have been manually reviewed.

## Automated live 10-language verification

The GitHub Actions workflow `.github/workflows/language-smoke-test.yml` runs the pinned v4 smoke test against the live Hugging Face sources. It targets 25 review samples per language (250 total), scans at most 20,000 records per language, validates pinned source revisions and dataset-card metadata, and uploads the complete review package as an Actions artifact.

A successful run establishes only that the bounded source-availability/screening test completed. It does **not** approve training: all selected records remain `PENDING`, the eight regional languages require native-speaker review, and source-level rights/provenance and intended-use obligations must be checked separately.

The Tier 1 importer is deliberately a separate Indonesian/English preflight; its success must not be described as completion of the 10-language stage.
