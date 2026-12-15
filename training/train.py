"""Reproducible SentencePiece-based DEX pretraining from random initialization.

This script requires a corpus produced by training/build_corpus.py. It never
loads pretrained weights. Checkpoints include optimizer state for exact resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import sentencepiece as spm

from model import DEXLanguageModel


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_tokens(corpus_path: Path, tokenizer_path: Path) -> torch.Tensor:
    if not corpus_path.exists() or corpus_path.stat().st_size == 0:
        raise ValueError("Approved corpus is missing or empty.")
    if not tokenizer_path.exists():
        raise ValueError("SentencePiece tokenizer model is missing.")
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    text = corpus_path.read_text(encoding="utf-8")
    ids = processor.encode(text, out_type=int)
    if len(ids) < 512:
        raise ValueError("Corpus is too small; at least 512 tokens are required for a meaningful smoke run.")
    return torch.tensor(ids, dtype=torch.long)


def split_tokens(tokens: torch.Tensor, validation_fraction: float = 0.05):
    if not 0.01 <= validation_fraction <= 0.25:
        raise ValueError("validation_fraction must be between 0.01 and 0.25.")
    split_at = int(len(tokens) * (1.0 - validation_fraction))
    if split_at < 256 or len(tokens) - split_at < 64:
        raise ValueError("Corpus is too small for the requested train/validation split.")
    return tokens[:split_at], tokens[split_at:]


def get_batch(source: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    max_start = len(source) - block_size - 1
    if max_start < 0:
        raise ValueError("Token stream is shorter than block_size + 1.")
    starts = torch.randint(max_start + 1, (batch_size,))
    x = torch.stack([source[int(i):int(i) + block_size] for i in starts])
    y = torch.stack([source[int(i) + 1:int(i) + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, eval_iters, device):
    model.eval()
    result = {}
    for name, source in (("train", train_data), ("validation", val_data)):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(source, batch_size, block_size, device)
            _, loss = model(x, y)
            losses.append(float(loss.item()))
        result[name] = sum(losses) / len(losses)
    model.train()
    return result


def save_checkpoint(path: Path, model, optimizer, step, best_validation_loss, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_validation_loss": best_validation_loss,
        "config": config,
    }, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Approved corpus.txt from build_corpus.py.")
    parser.add_argument("--tokenizer-model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("training/checkpoints/dex-small.pt"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    for name in ("steps", "batch_size", "block_size", "eval_interval", "eval_iters"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = spm.SentencePieceProcessor(model_file=str(args.tokenizer_model))
    tokens = load_tokens(args.data, args.tokenizer_model)
    train_data, val_data = split_tokens(tokens, args.validation_fraction)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DEXLanguageModel(
        vocab_size=tokenizer.get_piece_size(),
        block_size=args.block_size,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    start_step = 0
    best_val = float("inf")
    config = {
        "vocab_size": tokenizer.get_piece_size(),
        "block_size": args.block_size,
        "n_embd": 128,
        "n_head": 4,
        "n_layer": 4,
        "tokenizer_model": str(args.tokenizer_model),
        "tokenizer_sha256": file_sha256(args.tokenizer_model),
        "corpus_sha256": file_sha256(args.data),
        "seed": args.seed,
        "language_scope": ["id", "en"],
        "initialization": "random",
    }

    if args.resume:
        if not args.out.exists():
            raise FileNotFoundError("--resume requested but checkpoint does not exist.")
        checkpoint = torch.load(args.out, map_location=device, weights_only=False)
        if checkpoint.get("config") != config:
            raise ValueError("Checkpoint configuration does not match corpus/tokenizer/model settings.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        best_val = float(checkpoint["best_validation_loss"])

    model.train()
    for step in range(start_step + 1, start_step + args.steps + 1):
        x, y = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == start_step + args.steps:
            metrics = estimate_loss(
                model, train_data, val_data, args.batch_size, args.block_size,
                args.eval_iters, device,
            )
            print(json.dumps({"step": step, **metrics}, ensure_ascii=False))
            if metrics["validation"] < best_val:
                best_val = metrics["validation"]
                save_checkpoint(args.out.with_name(args.out.stem + "-best" + args.out.suffix),
                                model, optimizer, step, best_val, config)
            save_checkpoint(args.out, model, optimizer, step, best_val, config)

    metadata = {
        "checkpoint": str(args.out),
        "corpus_sha256": config["corpus_sha256"],
        "tokenizer_sha256": config["tokenizer_sha256"],
        "initialization": "random",
        "training_steps": start_step + args.steps,
        "best_validation_loss": best_val,
        "device": str(device),
        "warning": "A successful small run is an engineering smoke test, not proof of a capable chatbot.",
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
