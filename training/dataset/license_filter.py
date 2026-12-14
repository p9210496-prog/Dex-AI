"""Fail-closed per-document rights filter for DEX AI datasets.

Dataset-card/packaging licenses are deliberately ignored. This script reads only
item-level rights metadata and preserves provenance. Unknown, missing, or
ambiguous rights are quarantined. It does not provide legal clearance.
"""
import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ALIASES = {
    "public_domain": ("public domain", "public-domain", "pd", "us federal public domain"),
    "cc0": ("cc0", "cc0 1.0", "cc-zero"),
    "cc_by": ("cc by 4.0", "cc-by-4.0", "cc by 3.0", "cc-by-3.0", "attribution 4.0"),
    "mit": ("mit", "mit license"),
    "french_licence_ouverte": ("licence ouverte", "etalab"),
    "cc_by_sa": ("cc by-sa", "cc-by-sa", "creative commons attribution-sharealike", "gfdl", "gnu free documentation license"),
}
POLICIES = {
    "pd_cc0": {"public_domain", "cc0"},
    "attribution": {"public_domain", "cc0", "cc_by", "mit", "french_licence_ouverte"},
    "sharealike": {"public_domain", "cc0", "cc_by", "mit", "french_licence_ouverte", "cc_by_sa"},
    "all_recognized": set(ALIASES),
}
CRAWL_DATASETS = {"oscar-corpus/mOSCAR", "allenai/c4", "indonesian-nlp/mc4-id", "HuggingFaceFW/fineweb-2", "HPLT/HPLT2.0_cleaned", "HPLT/HPLT3.0"}


def canonicalize_license(value):
    if not isinstance(value, str) or not value.strip():
        return None
    text = unicodedata.normalize("NFKC", value).casefold().replace("_", " ")
    text = re.sub(r"\\s+", " ", text).strip()
    matches = []
    for category, aliases in ALIASES.items():
        if any(alias in text for alias in aliases):
            matches.append(category)
    # Composite labels can be ambiguous; never guess which license governs an item.
    return matches[0] if len(matches) == 1 else None


def classify_row(row, policy="pd_cc0"):
    reasons = []
    dataset = str(row.get("dataset_source") or row.get("dataset") or "")
    if dataset in CRAWL_DATASETS:
        reasons.append("web_crawl_underlying_rights_not_verified")
    raw_license = row.get("license")
    category = canonicalize_license(raw_license)
    if category is None:
        reasons.append("missing_or_ambiguous_item_license")
    elif category not in POLICIES[policy]:
        reasons.append("license_not_allowed_by_policy")
    source_url = row.get("source_url") or row.get("url")
    if not isinstance(source_url, str) or not source_url.startswith(("https://", "http://")):
        reasons.append("missing_source_url")
    return category, sorted(set(reasons))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("training/data/licensing"))
    parser.add_argument("--policy", choices=POLICIES, default="pd_cc0")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    accepted = 0
    total = 0
    with args.input.open(encoding="utf-8") as src, \\
         (args.out / "rights_eligible.jsonl").open("w", encoding="utf-8") as good, \\
         (args.out / "rights_quarantine.jsonl").open("w", encoding="utf-8") as bad:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("row must be a JSON object")
                category, reasons = classify_row(row, args.policy)
                result = dict(row)
                result["rights_category"] = category or "unknown"
                result["rights_policy"] = args.policy
                result["rights_status"] = "eligible_for_quality_review" if not reasons else "quarantine"
                result["rights_reasons"] = reasons
                result["input_line"] = line_no
                target = bad if reasons else good
                target.write(json.dumps(result, ensure_ascii=False) + "\\n")
                if reasons:
                    counts.update(reasons)
                else:
                    accepted += 1
            except Exception as exc:
                counts["invalid_json_or_record"] += 1
                bad.write(json.dumps({
                    "input_line": line_no,
                    "rights_status": "quarantine",
                    "rights_reasons": ["invalid_json_or_record"],
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                }, ensure_ascii=False) + "\\n")
    report = {
        "input_rows": total,
        "rights_eligible_for_quality_review": accepted,
        "quarantined_by_reason": dict(counts),
        "policy": args.policy,
        "eligible_file": str(args.out / "rights_eligible.jsonl"),
        "quarantine_file": str(args.out / "rights_quarantine.jsonl"),
        "training_approved": False,
        "warning": "Rights eligibility is not legal clearance. Eligible rows still require source-level review, attribution/share-alike compliance, quality filtering, deduplication, privacy and safety review.",
    }
    (args.out / "rights_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
