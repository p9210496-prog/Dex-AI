# DEX AI — PyTorch training starter

This directory contains the first small decoder-only Transformer prototype for DEX AI.

## Principles
- Model parameters are initialized randomly in `model.py`.
- No pretrained model weights or external model API are used.
- The starter tokenizer is character-level and is built only from the supplied corpus.
- This is an educational prototype, not yet a capable assistant or production model.

## Run in Google Colab or another Python environment

```bash
pip install -r requirements.txt
python train.py --data data/corpus.txt --steps 2000
```

Place your own UTF-8 plain-text training corpus at `data/corpus.txt`. Do not commit private or copyrighted datasets without permission. The script saves a checkpoint under `checkpoints/`.

## Current limitations
- Character-level tokenization is a temporary baseline; a multilingual subword tokenizer is a later milestone.
- The starter has no instruction tuning, evaluation suite, retrieval, safety layer, or chat serving integration.
- Training quality depends heavily on corpus quality, size, compute, and training time. A successful run does not mean the model is conversationally capable.

## Suggested next steps
1. Validate the code with a tiny permitted sample corpus.
2. Add a proper multilingual tokenizer and dataset pipeline.
3. Add validation loss, checkpoint resume, and reproducible experiment settings.
4. Train and evaluate on Google Colab before connecting any model to FastAPI.
