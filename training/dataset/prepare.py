"""Prepare licensed multilingual text datasets from Hugging Face for DEX AI."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from datasets import load_dataset


def clean_text(value):
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFC", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("training/data"))
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--max-per-language", type=int, default=50000,
                        help="Maximum accepted records per language across all sources; use 0 for no limit.")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    sources = config.get("sources", [])
    if not sources:
        raise ValueError("No sources configured. Copy sources.example.json to sources.json and add reviewed datasets.")

    args.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts = Counter()
    source_counts = Counter()
    combined_path = args.out / "combined.jsonl"
    corpus_path = args.out / "corpus.txt"

    with combined_path.open("w", encoding="utf-8") as records, corpus_path.open("w", encoding="utf-8") as corpus:
        for source in sources:
            required = ("dataset", "split", "text_column", "language")
            missing = [key for key in required if not source.get(key)]
            if missing:
                raise ValueError(f"Source is missing required fields {missing}: {source}")

            kwargs = {"split": source["split"], "streaming": True}
            if source.get("config"):
                dataset = load_dataset(source["dataset"], source["config"], **kwargs)
            else:
                dataset = load_dataset(source["dataset"], **kwargs)

            limit = source.get("max_rows")
            processed = 0
            for row in dataset:
                if limit is not None and processed >= int(limit):
                    break
                processed += 1
                text = clean_text(row.get(source["text_column"]))
                if len(text) < args.min_chars:
                    continue
                language = source["language"]
                if args.max_per_language > 0 and counts[language] >= args.max_per_language:
                    continue
                fingerprint = (language, text.casefold())
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)

                record = {"language": language, "text": text, "source": source["dataset"]}
                records.write(json.dumps(record, ensure_ascii=False) + "\n")
                corpus.write(text + "\n")
                counts[language] += 1
                source_counts[source["dataset"]] += 1

    summary = {
        "records_total": sum(counts.values()),
        "records_by_language": dict(sorted(counts.items())),
        "records_by_source": dict(sorted(source_counts.items())),
        "max_records_per_language": args.max_per_language,
        "note": "Deduplication is per language. Review licenses, quality, language labels, and balance before training."
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
