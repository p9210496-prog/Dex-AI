"""Non-destructive domain tagging for corpus review.

This script does not remove or approve records. It adds a coarse domain label
so later sampling and balancing can be done by domain rather than mixing all
text into one training pool.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

RULES = [
    ("gambling_spam", re.compile(
        r"\b(?:judi\s+online|situs\s+judi|slot\s+online|slot\s+gacor|"
        r"togel\s+online|poker\s+online|casino\s+online|betting\s+online)\b",
        re.I,
    )),
    ("government_legal", re.compile(
        r"\b(?:peraturan\s+(?:bupati|daerah|pemerintah)|keputusan\s+bupati|"
        r"undang-undang|lembaran\s+negara|dengan\s+rahmat\s+tuhan|"
        r"mengingat\s*:|menimbang\s*:|bupati\s+[A-Z])\b",
        re.I,
    )),
    ("encyclopedia", re.compile(
        r"\b(?:merupakan\s+(?:ibu\s+kota|negara|kota)|"
        r"terletak\s+di|dikenal\s+sebagai|sejarah\s+(?:kota|negara)|"
        r"populasi|wilayah\s+metropolitan)\b",
        re.I,
    )),
    ("news", re.compile(
        r"^(?:[A-Z][^\n]{0,50}\s*\(ANTARA\)|"
        r"(?:Jakarta|Doha|Istanbul|Bandung|Surabaya)\s*\(ANTARA\))",
        re.I,
    )),
    ("literature", re.compile(
        r"\b(?:chapter\s+\d+|bab\s+\d+|once\s+upon\s+a\s+time|"
        r"project\s+gutenberg|isbn)\b",
        re.I,
    )),
]

def classify(text):
    labels = [name for name, pattern in RULES if pattern.search(text or "")]
    if len(labels) > 1:
        return "mixed_or_uncertain"
    return labels[0] if labels else "general_or_unclassified"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("training/data/quality/candidates.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("training/data/quality"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    output = args.out / "categorized_candidates.jsonl"
    with args.input.open(encoding="utf-8") as source, output.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            label = classify(row.get("text", ""))
            row["domain_category"] = label
            counts[label] += 1
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "input_file": str(args.input),
        "output_file": str(output),
        "rows_by_domain": dict(counts),
        "training_approved": False,
        "warning": "Heuristic labels are for sampling and balancing only; manually review them before training.",
    }
    (args.out / "domain_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
