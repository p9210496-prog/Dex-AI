"""Create a reproducible manual-review sample from verified.jsonl.

This script does not change the source corpus or approve it for training.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("training/data/verified/verified.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("training/data/verified/manual_review_samples.jsonl"))
    parser.add_argument("--per-language", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--preview-chars", type=int, default=600)
    args = parser.parse_args()

    rows = defaultdict(list)
    with args.input.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            lang = row.get("language")
            if lang in {"id", "en"}:
                rows[lang].append((line_no, row))

    rng = random.Random(args.seed)
    selected = []
    for lang in ("id", "en"):
        pool = rows.get(lang, [])
        if not pool:
            raise SystemExit(f"No rows found for language={lang}")
        rng.shuffle(pool)
        for line_no, row in pool[:args.per_language]:
            selected.append({
                "language": lang,
                "original_line": line_no,
                "source": row.get("source"),
                "language_confidence": row.get("language_confidence"),
                "text": row.get("text", ""),
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(selected)} review samples to {args.out}")
    print(f"Sampling seed: {args.seed}; per language: {args.per_language}")
    for row in selected:
        preview = " ".join(row["text"].split())[:args.preview_chars]
        print("\n" + "=" * 78)
        print(f"LANG={row['language']} | line={row['original_line']} | source={row['source']}")
        print(f"detector_confidence={row['language_confidence']}")
        print(preview)


if __name__ == "__main__":
    main()
