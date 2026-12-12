"""Prepare quality-filtered multilingual text datasets for DEX AI.

This pipeline only prepares text. It does not download or use pretrained model weights.
"""
import argparse
import html
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from datasets import load_dataset

WIKI_NOISE = re.compile(
    r"(\{\||\|\}|\{\{|\}\}|\[\[|\]\]|<\/?(div|table|tr|td|th|ref|gallery|nowiki|br)\b|"
    r"\b(edit|edit source|references|external links|see also|contents|navigation|main page)\b)",
    re.IGNORECASE,
)
URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SPACE = re.compile(r"\s+")


def clean_text(value):
    if not isinstance(value, str):
        return ""
    value = html.unescape(unicodedata.normalize("NFC", value))
    value = re.sub(r"<[^>]{1,300}>", " ", value)
    value = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]", r"\1", value)
    value = re.sub(r"\[https?://[^ ]+ ([^\]]+)\]", r"\1", value)
    value = re.sub(r"\{\{[^{}]{0,500}\}\}", " ", value)
    value = re.sub(r"\[\[?(?:Kategori|Category|File|Berkas):[^\]]+\]\]?", " ", value, flags=re.I)
    value = re.sub(r"={2,}\s*(.*?)\s*={2,}", r" \1. ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def quality_reason(text, min_chars=80, min_words=12):
    if len(text) < min_chars:
        return "too_short"
    if len(text.split()) < min_words:
        return "too_few_words"
    if WIKI_NOISE.search(text):
        return "wiki_markup_or_navigation"
    if URL.search(text):
        return "contains_url"
    if text.count("|") >= 3 or text.count("=") >= 8 or text.count("<") >= 2:
        return "markup_heavy"
    words = text.split()
    if len(words) >= 12 and len(set(w.casefold() for w in words)) / len(words) < 0.35:
        return "low_word_diversity"
    if re.search(r"(.)\1{9,}", text):
        return "repeated_characters"
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("training/data"))
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--min-words", type=int, default=12)
    parser.add_argument("--max-per-language", type=int, default=50000)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    sources = config.get("sources", [])
    if not sources:
        raise ValueError("No sources configured. Review and configure a dataset source first.")

    args.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts, source_counts, rejected = Counter(), Counter(), Counter()
    combined_path, corpus_path = args.out / "combined.jsonl", args.out / "corpus.txt"
    with combined_path.open("w", encoding="utf-8") as records, corpus_path.open("w", encoding="utf-8") as corpus:
        for source in sources:
            required = ("dataset", "split", "text_column", "language")
            missing = [key for key in required if not source.get(key)]
            if missing:
                raise ValueError(f"Source missing {missing}: {source}")
            kwargs = {"split": source["split"], "streaming": True}
            ds = load_dataset(source["dataset"], source.get("config"), **kwargs) if source.get("config") else load_dataset(source["dataset"], **kwargs)
            lang = source["language"]
            row_limit = source.get("max_rows")
            processed = 0
            for row in ds:
                if row_limit is not None and processed >= int(row_limit):
                    break
                processed += 1
                text = clean_text(row.get(source["text_column"]))
                reason = quality_reason(text, args.min_chars, args.min_words)
                if reason:
                    rejected[f"{lang}:{reason}"] += 1
                    continue
                fingerprint = (lang, re.sub(r"[^\w]+", " ", text.casefold()).strip())
                if fingerprint in seen:
                    rejected[f"{lang}:duplicate"] += 1
                    continue
                seen.add(fingerprint)
                records.write(json.dumps({"language": lang, "text": text, "source": source["dataset"], "config": source.get("config")}, ensure_ascii=False) + "\n")
                corpus.write(text + "\n")
                counts[lang] += 1
                source_counts[source["dataset"]] += 1
                if args.max_per_language > 0 and counts[lang] >= args.max_per_language:
                    break

    summary = {
        "records_total": sum(counts.values()),
        "records_by_language": dict(sorted(counts.items())),
        "records_by_source": dict(sorted(source_counts.items())),
        "rejected_by_reason": dict(sorted(rejected.items())),
        "quality_thresholds": {"min_chars": args.min_chars, "min_words": args.min_words},
        "max_records_per_language": args.max_per_language,
        "warning": "A quality filter cannot verify that every sample is truly in its declared language. Manually review samples and licenses before training."
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
