"""Fail-closed rights gate for DEX AI corpus candidates.

Accepts either verified item metadata or an explicitly configured dataset-card
license. It preserves provenance and never declares training/legal approval.
"""
import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

POLICIES = {
    "pd_cc0": {"public_domain", "cc0"},
    "attribution": {"public_domain", "cc0", "cc_by", "mit", "apache_2_0", "licence_ouverte"},
    "sharealike": {"public_domain", "cc0", "cc_by", "mit", "apache_2_0", "licence_ouverte", "cc_by_sa", "gfdl"},
    "all_recognized": {"public_domain", "cc0", "cc_by", "mit", "apache_2_0", "licence_ouverte", "cc_by_sa", "gfdl"},
}
CRAWL_DATASETS = {
    "oscar-corpus/mOSCAR", "allenai/c4", "indonesian-nlp/mc4-id",
    "HuggingFaceFW/fineweb-2", "HPLT/HPLT2.0_cleaned", "HPLT/HPLT3.0",
}


def _norm(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
    return re.sub(r"\s+", " ", value.replace("_", " "))


def canonicalize_license(value):
    """Recognize exact license identifiers/expressions; avoid substring guesses."""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = _norm(value)
    compact = re.sub(r"[\s_-]+", "", raw)
    if raw in {"public domain", "public-domain", "pd", "us federal public domain",
               "united states federal public domain", "public domain mark"}:
        return "public_domain"
    if "creativecommons.org/publicdomain/zero/1.0" in raw or compact in {
        "cc0", "cc01.0", "cczero", "cczero1.0", "cc01.0universal"
    }:
        return "cc0"
    if ("creativecommons.org/licenses/by-sa/" in raw or
        compact in {"ccbysa3.0", "ccbysa4.0", "ccby-sa3.0", "ccby-sa4.0"} or
        raw in {"gfdl", "gnu free documentation license", "gnu free documentation licence"}):
        return "gfdl" if raw in {"gfdl", "gnu free documentation license", "gnu free documentation licence"} else "cc_by_sa"
    if ("creativecommons.org/licenses/by/" in raw or
        compact in {"ccby3.0", "ccby4.0", "ccby2.0", "ccby1.0"} or
        raw in {"creative commons attribution 3.0", "creative commons attribution 4.0"}):
        return "cc_by"
    if raw in {"mit", "mit license", "mit licence", "the mit license"}:
        return "mit"
    if raw in {"apache 2.0", "apache-2.0", "apache license 2.0", "apache license, version 2.0"}:
        return "apache_2_0"
    if raw in {"licence ouverte", "licence ouverte 2.0", "etalab open licence 2.0",
               "etalab licence ouverte 2.0", "licence ouverte / open licence"}:
        return "licence_ouverte"
    return None


def _license_values(row):
    value = row.get("licenses")
    if value is None:
        value = row.get("license")
    if value is None and isinstance(row.get("metadata"), dict):
        value = row["metadata"].get("license")
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [x for x in value if isinstance(x, str)]
    return []


def _source_url(row):
    value = row.get("source_url") or row.get("url")
    if not value and isinstance(row.get("metadata"), dict):
        value = row["metadata"].get("url")
    if not value:
        value = row.get("identifier")
    if not isinstance(value, str):
        return None
    parsed = urlparse(value.strip())
    return value.strip() if parsed.scheme in {"http", "https"} and parsed.netloc else None


def classify_row(row, policy="pd_cc0"):
    if policy not in POLICIES:
        raise ValueError(f"Unknown rights policy: {policy}")
    reasons = []
    dataset = str(row.get("dataset_source") or row.get("dataset") or "")
    rights_basis = row.get("rights_basis")
    if rights_basis not in {"item_metadata", "dataset_card"}:
        reasons.append("missing_or_unverified_rights_basis")
    if dataset in CRAWL_DATASETS and rights_basis != "item_metadata":
        reasons.append("web_crawl_requires_item_level_rights")
    categories = []
    for value in _license_values(row):
        category = canonicalize_license(value)
        if category and category not in categories:
            categories.append(category)
    allowed = [category for category in categories if category in POLICIES[policy]]
    if not categories:
        reasons.append("missing_or_ambiguous_license")
        selected = None
    elif not allowed:
        reasons.append("license_not_allowed_by_policy")
        selected = categories[0]
    else:
        # For dual-licensed records, choose a policy-compatible license and
        # retain the complete original license list in the output.
        selected = allowed[0]
    if _source_url(row) is None:
        reasons.append("missing_source_url")
    return selected, sorted(set(reasons))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("training/data/licensing"))
    parser.add_argument("--policy", choices=POLICIES, default="sharealike")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    accepted = 0
    total = 0
    with args.input.open(encoding="utf-8") as src, \
         (args.out / "rights_eligible.jsonl").open("w", encoding="utf-8") as good, \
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
                target.write(json.dumps(result, ensure_ascii=False) + "\n")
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
                }, ensure_ascii=False) + "\n")
    report = {
        "input_rows": total,
        "rights_eligible_for_quality_review": accepted,
        "quarantined_by_reason": dict(counts),
        "policy": args.policy,
        "eligible_file": str(args.out / "rights_eligible.jsonl"),
        "quarantine_file": str(args.out / "rights_quarantine.jsonl"),
        "training_approved": False,
        "warning": "Rights eligibility is not legal clearance. Eligible rows still require attribution/share-alike compliance, source and license review, quality, deduplication, privacy and safety checks.",
    }
    (args.out / "rights_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
