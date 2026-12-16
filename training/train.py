"""Reproducible, balanced SentencePiece pretraining from random initialization."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import sentencepiece as spm
import torch

try:
    from .model import DEXLanguageModel
except ImportError:  # Supports running this file directly from training/.
    from model import DEXLanguageModel


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_approval_bundle(data_id: Path, data_en: Path, summary_path: Path, manifest_path: Path) -> dict:
    """Verify the approved corpus summary, manifest, and exact corpus bytes."""
    if not summary_path.exists() or not manifest_path.exists():
        raise FileNotFoundError("An approval manifest and corpus_build_summary.json are required.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if summary.get("training_approved") is not True or summary.get("corpus_written") is not True:
        raise ValueError("Corpus summary is not explicitly approved for training.")
    if manifest.get("training_approved") is not True:
        raise ValueError("Approval manifest must explicitly set training_approved=true.")
    if summary.get("approval_manifest_sha256") != hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError("Approval manifest has changed since the approved corpus was built.")
    expected = summary.get("corpus_sha256") or {}
    for path, key in ((data_id, "corpus_id.txt"), (data_en, "corpus_en.txt")):
        if not path.exists() or expected.get(key) != file_sha256(path):
            raise ValueError(f"Corpus file hash does not match approved build summary: {path}")
    counts = summary.get("approved_records_by_language", {})
    if counts.get("id", 0) < 1 or counts.get("en", 0) < 1:
        raise ValueError("Approved corpus must contain both Indonesian and English records.")
    return {
        "approval_manifest_sha256": summary["approval_manifest_sha256"],
        "corpus_id_sha256": expected["corpus_id.txt"],
        "corpus_en_sha256": expected["corpus_en.txt"],
        "reviewer": summary.get("reviewer"),
        "reviewed_at": summary.get("reviewed_at"),
    }


def load_tokens(corpus_path: Path, tokenizer_path: Path) -> torch.Tensor:
    if not corpus_path.exists() or corpus_path.stat().st_size == 0:
        raise ValueError(f"Approved corpus is missing or empty: {corpus_path}")
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    encoded = processor.encode(corpus_path.read_text(encoding="utf-8"), out_type=int)
    if len(encoded) < 512:
        raise ValueError(f"Corpus {corpus_path} is too small; at least 512 tokens are required.")
    return torch.tensor(encoded, dtype=torch.long)


def split_tokens(tokens: torch.Tensor, validation_fraction: float = 0.05, block_size: int = 128):
    if not 0.01 <= validation_fraction <= 0.25:
        raise ValueError("validation_fraction must be between 0.01 and 0.25.")
    if block_size < 2:
        raise ValueError("block_size must be at least 2.")
    split_at = int(len(tokens) * (1.0 - validation_fraction))
    minimum_partition = block_size + 2
    if split_at < minimum_partition or len(tokens) - split_at < minimum_partition:
        raise ValueError(
            f"Each train/validation partition needs at least {minimum_partition} tokens "
            "for the configured block_size."
        )
    return tokens[:split_at], tokens[split_at:]


def get_batch(source: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    max_start = len(source) - block_size - 1
    if max_start < 0:
        raise ValueError("Token stream is shorter than block_size + 1.")
    starts = torch.randint(max_start + 1, (batch_size,))
    x = torch.stack([source[int(i):int(i) + block_size] for i in starts])
    y = torch.stack([source[int(i) + 1:int(i) + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def get_balanced_batch(id_data: torch.Tensor, en_data: torch.Tensor, batch_size: int,
                       block_size: int, device: torch.device):
    """Sample both languages in every batch and reject invalid batch settings."""
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2 for bilingual sampling.")
    if block_size < 2:
        raise ValueError("block_size must be at least 2.")
    id_count = (batch_size + 1) // 2
    en_count = batch_size // 2
    id_x, id_y = get_batch(id_data, id_count, block_size, device)
    en_x, en_y = get_batch(en_data, en_count, block_size, device) if en_count else (
        id_x[:0], id_y[:0]
    )
    x = torch.cat((id_x, en_x), dim=0)
    y = torch.cat((id_y, en_y), dim=0)
    order = torch.randperm(batch_size, device=device)
    return x[order], y[order]


@torch.no_grad()
def estimate_loss(model, train_id, train_en, val_id, val_en, batch_size,
                  block_size, eval_iters, device):
    if batch_size < 2 or eval_iters < 1:
        raise ValueError("batch_size must be at least 2 and eval_iters must be positive.")
    was_training = model.training
    model.eval()
    result = {}
    try:
        for split_name, id_source, en_source in (
            ("train", train_id, train_en),
            ("validation", val_id, val_en),
        ):
            language_losses = {"id": [], "en": []}
            for _ in range(eval_iters):
                for language, source in (("id", id_source), ("en", en_source)):
                    x, y = get_batch(source, max(1, batch_size // 2), block_size, device)
                    _, loss = model(x, y)
                    language_losses[language].append(float(loss.item()))
            id_loss = sum(language_losses["id"]) / len(language_losses["id"])
            en_loss = sum(language_losses["en"]) / len(language_losses["en"])
            result[f"{split_name}_id"] = id_loss
            result[f"{split_name}_en"] = en_loss
            result[split_name] = (id_loss + en_loss) / 2.0
    finally:
        model.train(was_training)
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
    parser.add_argument("--data-id", type=Path, required=True, help="Approved corpus_id.txt.")
    parser.add_argument("--data-en", type=Path, required=True, help="Approved corpus_en.txt.")
    parser.add_argument("--tokenizer-model", type=Path, required=True)
    parser.add_argument("--approval-summary", type=Path, required=True,
                        help="corpus_build_summary.json produced by training/build_corpus.py.")
    parser.add_argument("--approval-manifest", type=Path, required=True,
                        help="Exact human-reviewed approval manifest used by build_corpus.py.")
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
    if args.batch_size < 2:
        raise ValueError("batch_size must be at least 2 for bilingual sampling.")
    if not args.tokenizer_model.exists():
        raise FileNotFoundError(f"Tokenizer model not found: {args.tokenizer_model}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    approval = verify_approval_bundle(
        args.data_id, args.data_en, args.approval_summary, args.approval_manifest
    )
    processor = spm.SentencePieceProcessor(model_file=str(args.tokenizer_model))
    id_tokens = load_tokens(args.data_id, args.tokenizer_model)
    en_tokens = load_tokens(args.data_en, args.tokenizer_model)
    train_id, val_id = split_tokens(id_tokens, args.validation_fraction, args.block_size)
    train_en, val_en = split_tokens(en_tokens, args.validation_fraction, args.block_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DEXLanguageModel(
        vocab_size=processor.get_piece_size(),
        block_size=args.block_size,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    start_step = 0
    best_val = float("inf")
    config = {
        "vocab_size": processor.get_piece_size(),
        "block_size": args.block_size,
        "n_embd": 128,
        "n_head": 4,
        "n_layer": 4,
        "tokenizer_model": str(args.tokenizer_model),
        "tokenizer_sha256": file_sha256(args.tokenizer_model),
        "corpus_id_sha256": file_sha256(args.data_id),
        "corpus_en_sha256": file_sha256(args.data_en),
        "approval_manifest_sha256": approval["approval_manifest_sha256"],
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
    last_step = start_step + args.steps
    for step in range(start_step + 1, last_step + 1):
        x, y = get_balanced_batch(train_id, train_en, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == start_step + 1 or step % args.eval_interval == 0 or step == last_step:
            metrics = estimate_loss(
                model, train_id, train_en, val_id, val_en, args.batch_size,
                args.block_size, args.eval_iters, device,
            )
            print(json.dumps({"step": step, **metrics}, ensure_ascii=False))
            if metrics["validation"] < best_val:
                best_val = metrics["validation"]
                save_checkpoint(args.out.with_name(args.out.stem + "-best" + args.out.suffix),
                                model, optimizer, step, best_val, config)
            save_checkpoint(args.out, model, optimizer, step, best_val, config)

    metadata = {
        "checkpoint": str(args.out),
        "corpus_id_sha256": config["corpus_id_sha256"],
        "corpus_en_sha256": config["corpus_en_sha256"],
        "approval_manifest_sha256": config["approval_manifest_sha256"],
        "reviewer": approval["reviewer"],
        "reviewed_at": approval["reviewed_at"],
        "tokenizer_sha256": config["tokenizer_sha256"],
        "initialization": "random",
        "training_steps": last_step,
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
