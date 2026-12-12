# DEX AI multilingual dataset pipeline

This pipeline prepares permitted text datasets for DEX AI training. It does not download model weights and does not use a pretrained language model.

## Setup

From the repository root:

```bash
pip install -r training/dataset/requirements.txt
```

## Configure sources

Copy `sources.example.json` to `sources.json` and replace the example dataset ID with a real Hugging Face dataset ID that you have checked for:
- a suitable license allowing the intended use,
- the correct language and text column,
- quality and provenance,
- the dataset's terms and access requirements.

Do not commit private data, credentials, or datasets whose licenses do not permit your intended use.

Each source needs:
- `dataset`: Hugging Face dataset ID
- `config`: optional dataset configuration name
- `split`: dataset split, usually `train`
- `text_column`: column containing text
- `language`: one code from `languages.json`
- `max_rows`: optional row limit

## Run

```bash
python training/dataset/prepare.py --config training/dataset/sources.json --out training/data
```

The pipeline writes:
- `training/data/combined.jsonl`: records with language codes and text
- `training/data/corpus.txt`: plain-text corpus for the current starter trainer
- `training/data/summary.json`: counts per language and source

## Important

The 50-language list is a target coverage list, not a claim that data has already been collected. Start with a small, balanced, legally usable sample and inspect it before scaling. The current character-level training script is only a prototype. SentencePiece is included as a dependency for the next tokenizer integration step; this pipeline does not yet train or apply that tokenizer.
