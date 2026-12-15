"""Train a bilingual SentencePiece tokenizer from an approved corpus."""
from __future__ import annotations

import argparse
from pathlib import Path


def train(input_path: Path, model_prefix: Path, vocab_size: int = 8000) -> Path:
    if vocab_size < 256:
        raise ValueError("vocab_size must be at least 256.")
    if not input_path.exists() or input_path.stat().st_size == 0:
        raise ValueError("Approved corpus is missing or empty.")
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("Install training/requirements.txt to use SentencePiece.") from exc

    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=str(input_path),
        model_prefix=str(model_prefix),
        model_type="unigram",
        vocab_size=vocab_size,
        character_coverage=0.9995,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        byte_fallback=True,
        hard_vocab_limit=False,
        shuffle_input_sentence=True,
        input_sentence_size=1_000_000,
        num_threads=4,
    )
    model_path = model_prefix.with_suffix(".model")
    if not model_path.exists():
        raise RuntimeError("SentencePiece did not produce a model file.")
    return model_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Approved corpus.txt from build_corpus.py.")
    parser.add_argument("--model-prefix", type=Path, default=Path("training/tokenizer/dex_bilingual"))
    parser.add_argument("--vocab-size", type=int, default=8000)
    args = parser.parse_args()
    print(train(args.input, args.model_prefix, args.vocab_size))


if __name__ == "__main__":
    main()
