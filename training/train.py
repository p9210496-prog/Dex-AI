"""Train the starter DEX model on a plain-text corpus from random initialization."""

import argparse
import json
from pathlib import Path

import torch

from model import DEXLanguageModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="UTF-8 .txt training corpus")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/dex-small.pt"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()

    text = args.data.read_text(encoding="utf-8")
    if len(text) < args.block_size + 2:
        raise ValueError("Training corpus is too short for the selected block size")
    # Starter tokenizer: character-level, learned only from this corpus (not pretrained).
    alphabet = sorted(set(text))
    stoi = {char: index for index, char in enumerate(alphabet)}
    encoded = torch.tensor([stoi[char] for char in text], dtype=torch.long)
    split = int(len(encoded) * 0.9)
    if split <= args.block_size + 1:
        raise ValueError("Training corpus is too short; add more text or reduce --block-size")
    train_data = encoded[:split]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DEXLanguageModel(vocab_size=len(alphabet), block_size=args.block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def batch(source):
        max_start = len(source) - args.block_size - 1
        starts = torch.randint(max_start + 1, (args.batch_size,))
        x = torch.stack([source[i:i + args.block_size] for i in starts]).to(device)
        y = torch.stack([source[i + 1:i + args.block_size + 1] for i in starts]).to(device)
        return x, y

    model.train()
    for step in range(1, args.steps + 1):
        x, y = batch(train_data)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print(f"step={step} train_loss={loss.item():.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "vocab": alphabet,
                "config": {"vocab_size": len(alphabet), "block_size": args.block_size}}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps({"vocab": alphabet}, ensure_ascii=False), encoding="utf-8")
    print(f"Saved checkpoint to {args.out} on {device}")
    print("Note: this is an experimental character-level starter, not a production chatbot.")


if __name__ == "__main__":
    main()
