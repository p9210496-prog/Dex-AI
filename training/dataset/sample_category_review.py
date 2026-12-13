"""Create deterministic, category-stratified manual-review samples.

The script never changes source rows or approves data for training. It writes
review copies with blank human-review fields; heuristic labels remain provisional.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

DEFAULT_CATEGORIES = ("general_or_unclassified", "mixed_or_uncertain", "news", "encyclopedia_reference")


def sample_rows(rows, categories=DEFAULT_CATEGORIES, per_category=30, seed=20261213):
    rng = random.Random(seed)
    grouped = {category: [] for category in categories}
    for line_no, row in enumerate(rows, 1):
        category = row.get("domain_category", "missing_category")
        if category in grouped:
            grouped[category].append((line_no, row))

    selected = []
    for category in categories:
        pool = grouped[category][:]
        rng.shuffle(pool)
        for line_no, row in pool[:per_category]:
            review_row = dict(row)
            review_row.update({
                "review_sample_category": category,
                "review_source_line": line_no,
                "human_review_status": "pending",
                "human_review_decision": "",
                "human_review_notes": "",
            })
            selected.append(review_row)
    return selected, {category: len(grouped[category]) for category in categories}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("training/data/quality/categorized_candidates.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("training/data/quality/manual_review_samples.jsonl"))
    parser.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES))
    parser.add_argument("--per-category", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    if args.per_category < 1:
        parser.error("--per-category must be at least 1")

    rows = []
    with args.input.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                rows.append(json.loads(line))

    selected, available = sample_rows(rows, tuple(args.categories), args.per_category, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as target:
        for row in selected:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")

    sampled = Counter(row["review_sample_category"] for row in selected)
    summary = {
        "input_file": str(args.input),
        "output_file": str(args.out),
        "seed": args.seed,
        "requested_per_category": args.per_category,
        "available_by_category": available,
        "sampled_by_category": dict(sampled),
        "total_sampled": len(selected),
        "review_fields": ["human_review_status", "human_review_decision", "human_review_notes"],
        "training_approved": False,
        "warning": "Samples require human review. Heuristic categories, source licenses, provenance, privacy, and safety are not approved by this script.",
    }
    summary_path = args.out.with_name("manual_review_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for row in selected:
        text = " ".join(str(row.get("text", "")).split())
        print("\n" + "=" * 72)
        print(f"CATEGORY={row['review_sample_category']} | SOURCE_LINE={row['review_source_line']} | LANG={row.get('language')}")
        print(f"SOURCE={row.get('source')} | QUALITY={row.get('quality_status')} | REASONS={row.get('quality_reasons')}")
        print(text[:500])


if __name__ == "__main__":
    main()
