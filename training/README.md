# DEX AI — Model training pipeline

DEX AI is designed as a general-purpose assistant, not only a language-learning tool. The first base-model language scope is Indonesian and English. The base model is initialized from random weights; no pretrained LLM is loaded.

## Safe, reproducible sequence

1. Import bounded samples using `training/dataset/tier1_import.py`. These are candidates only.
2. Manually review the rights, source provenance, attribution/ShareAlike duties, privacy, quality, safety, and contamination of every record.
3. Start from `training/approval_manifest.example.json`. Replace every placeholder with an exact 40-character dataset commit SHA and the exact licenses a human has reviewed for that source. Set the manifest and each source to approved only after rights, upstream terms, attribution, and ShareAlike obligations have been checked. The record JSONL must have `rights_review_status=approved` and `manual_rights_review_required=false`. The builder rejects missing, unrecognized, or unapproved per-record licenses.
4. Build corpus files using `training/build_corpus.py`. This builder fails closed, removes stale corpus files before rebuilding, and writes a SHA-256 approval summary only if every row passes.
5. Train a bilingual SentencePiece tokenizer with `training/train_tokenizer.py`.
6. Train the randomly initialized model using `training/train.py`. The trainer requires the exact approval manifest and build summary and verifies their hashes against both corpus files before any training step. Batches are balanced across Indonesian and English; the loop reports separate train/validation losses and writes resumable checkpoints.

## Commands

From the repository root:

```bash
python -m pip install -r training/requirements.txt
python -m unittest discover -s training/tests -p "test_*.py" -v
python training/build_corpus.py --input training/data/reviewed/approved.jsonl --approval-manifest training/data/reviewed/approval_manifest.json --out training/data/approved
python training/train_tokenizer.py --input training/data/approved/corpus.txt --model-prefix training/tokenizer/dex_bilingual --vocab-size 8000
python training/train.py --data-id training/data/approved/corpus_id.txt --data-en training/data/approved/corpus_en.txt --tokenizer-model training/tokenizer/dex_bilingual.model --approval-summary training/data/approved/corpus_build_summary.json --approval-manifest training/data/reviewed/approval_manifest.json --steps 2000
```

The example paths are created only after the human review stage. Never point the corpus builder at raw preflight candidate files. The approval manifest binds each source to its exact revision and allowed licenses; a different or missing record license is rejected. The manifest binds each approved source to its immutable revision and exact allowed license set; a record with a different license is rejected. The SHA-256 checks detect accidental changes to the reviewed manifest or corpus, but they are integrity checks, not a digital signature or legal opinion.

## Model limitations

The starter architecture remains small (4 layers, 4 attention heads, 128-dimensional embeddings, 128-token context). It can verify the training pipeline but is not yet a capable general assistant. Real capability will require a much larger approved corpus, more compute, instruction tuning, evaluation, safety testing, and serving work.

C++ may later optimize inference/runtime components; it does not replace the Python/PyTorch training pipeline.
