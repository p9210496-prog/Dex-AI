# DEX AI — Model training pipeline

The DEX base model is a decoder-only Transformer initialized from random weights.
It is intended to learn Indonesian and English first; this is not a language-learning-only product. The eventual assistant is intended for general-purpose tasks, but that requires sufficient approved data, compute, evaluations, and deployment work.

## Safe, reproducible sequence

1. Import bounded samples using `training/dataset/tier1_import.py`. These files are candidates only.
2. Manually inspect data, rights, attribution/ShareAlike duties, privacy, quality, contamination, and source provenance.
3. Create an owner-reviewed approval manifest and a JSONL file whose individual records have `rights_review_status=approved` and `manual_rights_review_required=false`.
4. Build corpus files using `training/build_corpus.py`. The builder fails closed and writes no corpus if any row is unapproved or invalid.
5. Train a bilingual SentencePiece tokenizer with `training/train_tokenizer.py`.
6. Run a small random-initialization experiment with `training/train.py`. It reports train/validation loss and writes resumable checkpoints.

## Commands

From the repository root:

```bash
python -m pip install -r training/requirements.txt
python -m unittest discover -s training/tests -p "test_*.py" -v
python training/build_corpus.py --input training/data/reviewed/approved.jsonl --approval-manifest training/data/reviewed/approval_manifest.json --out training/data/approved
python training/train_tokenizer.py --input training/data/approved/corpus.txt --model-prefix training/tokenizer/dex_bilingual --vocab-size 8000
python training/train.py --data training/data/approved/corpus.txt --tokenizer-model training/tokenizer/dex_bilingual.model --steps 2000
```

The example paths above are created only after the human review stage. Never point the builder at the raw preflight candidate files.

## Model limitations

The current starter architecture is small (4 layers, 4 attention heads, 128-dimensional embeddings, 128-token context). It is suitable for pipeline and compute experiments, not for claiming a capable general assistant. Real capability will require a much larger, balanced corpus and substantially more compute, instruction tuning, evaluation, safety testing, and serving work.

C++ can be considered later for optimized inference/runtime components; it does not replace the Python/PyTorch training pipeline.
