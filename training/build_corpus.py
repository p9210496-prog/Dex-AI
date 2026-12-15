"""Build a training corpus only from explicitly approved Tier 1 records.

The preflight candidate files are never accepted directly. An owner-supplied
approval manifest and per-record approval metadata are required.
"""
from __future__ import annotations

import argparse
import json
import sys
import hashlib
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
if str(DATASET_DIR) not in sys.path:
    sys.path.insert(0, str(DATASET_DIR))

from license_filter import canonicalize_license, classify_row
from quality_filter import inspect_row


LANGUAGES = {"id", "en"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    required = ("reviewer", "reviewed_at", "sources")
    missing = [key for key in required if not manifest.get(key)]
    if missing:
        raise ValueError(f"Approval manifest missing required fields: {missing}")
    if manifest.get("training_approved") is not True:
        raise ValueError("Approval manifest must explicitly set training_approved=true.")
    try:
        datetime.fromisoformat(str(manifest["reviewed_at"]).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("reviewed_at must be an ISO-8601 date or timestamp.") from exc
    if not isinstance(manifest["sources"], list) or not manifest["sources"]:
        raise ValueError("Approval manifest sources must be a non-empty list.")

    approved_sources = {}
    for item in manifest["sources"]:
        if not isinstance(item, dict):
            raise ValueError("Each approval source must be an object.")
        source_id = str(item.get("source_id") or "").strip()
        revision = str(item.get("dataset_revision") or "").strip()
        if not source_id or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Every approved source needs a pinned 40-character lowercase commit SHA.")
        if item.get("rights_review_status") != "approved":
            raise ValueError(f"Source {source_id} is not marked rights_review_status=approved.")
        raw_licenses = item.get("licenses")
        if not isinstance(raw_licenses, list) or not raw_licenses:
            raise ValueError(f"Source {source_id} must list the exact reviewed licenses.")
        license_categories = {
            canonicalize_license(value) for value in raw_licenses if isinstance(value, str)
        }
        license_categories.discard(None)
        if not license_categories:
            raise ValueError(f"Source {source_id} has no recognized reviewed license.")
        if source_id in approved_sources:
            raise ValueError(f"Duplicate source_id in approval manifest: {source_id}")
        approved_sources[source_id] = {
            "dataset_revision": revision,
            "license_categories": license_categories,
        }
    return {**manifest, "_approved_sources": approved_sources}


def validate_record(row: dict, approved_sources: dict, policy: str = "sharealike") -> list[str]:
    errors = []
    language = row.get("language")
    if language not in LANGUAGES:
        errors.append("language_not_supported")
    source_id = str(row.get("source_id") or "")
    source_approval = approved_sources.get(source_id)
    if not source_approval:
        errors.append("source_not_in_approval_manifest")
    else:
        if row.get("dataset_revision") != source_approval["dataset_revision"]:
            errors.append("dataset_revision_not_approved")
        row_license_values = row.get("licenses")
        if row_license_values is None:
            row_license_values = row.get("license")
        if isinstance(row_license_values, str):
            row_license_values = [row_license_values]
        elif not isinstance(row_license_values, (list, tuple)):
            row_license_values = []
        row_license_categories = {
            canonicalize_license(value) for value in row_license_values
            if isinstance(value, str)
        }
        row_license_categories.discard(None)
        approved_license_categories = source_approval["license_categories"]
        if not row_license_categories or not row_license_categories.issubset(approved_license_categories):
            errors.append("license_not_approved_in_manifest")
    if row.get("rights_review_status") != "approved":
        errors.append("record_rights_not_approved")
    if row.get("manual_rights_review_required") is not False:
        errors.append("manual_review_still_required")
    if not row.get("source_record_id"):
        errors.append("missing_source_record_id")
    if not row.get("source_url"):
        errors.append("missing_source_url")
    if not row.get("dataset_source"):
        errors.append("missing_dataset_source")

    _, rights_reasons = classify_row(row, policy)
    errors.extend(rights_reasons)
    _, quality_reasons = inspect_row(
        {"text": row.get("text", "")}, min_chars=120, min_words=20
    )
    errors.extend(quality_reasons)
    return sorted(set(errors))


def build(input_path: Path, manifest_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale corpus products before even reading the new manifest, so a
    # failed or unapproved rebuild cannot leave yesterday's corpus in place.
    for stale_name in ("corpus.txt", "corpus_id.txt", "corpus_en.txt"):
        stale_path = output_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    manifest = load_manifest(manifest_path)
    approved_sources = manifest["_approved_sources"]
    policy = str(manifest.get("rights_policy") or "sharealike")

    accepted = {"id": [], "en": []}
    failures = Counter()
    duplicates = {"id": set(), "en": set()}
    total = 0

    with input_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                failures["invalid_json"] += 1
                continue
            if not isinstance(row, dict):
                failures["record_not_object"] += 1
                continue
            reasons = validate_record(row, approved_sources, policy)
            language = row.get("language")
            if not reasons:
                fingerprint = " ".join(str(row["text"]).casefold().split())
                if fingerprint in duplicates[language]:
                    reasons.append("duplicate")
                else:
                    duplicates[language].add(fingerprint)
            if reasons:
                for reason in reasons:
                    failures[reason] += 1
                continue
            accepted[language].append(str(row["text"]).strip())

    summary = {
        "input_rows": total,
        "approved_records_by_language": {key: len(value) for key, value in accepted.items()},
        "rejected_by_reason": dict(failures),
        "reviewer": manifest["reviewer"],
        "reviewed_at": manifest["reviewed_at"],
        "approval_manifest_sha256": file_sha256(manifest_path),
        "rights_policy": policy,
        "training_approved": False,
        "corpus_written": False,
    }

    # Fail closed: do not emit any training corpus when even one input record
    # lacks approval, traceable rights, quality, or a supported language.
    if failures:
        summary["error"] = "At least one record failed approval/rights/quality validation; no corpus was written."
        (output_dir / "corpus_build_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        raise ValueError(json.dumps(summary, ensure_ascii=False))

    if not accepted["id"] or not accepted["en"]:
        summary["error"] = "Both Indonesian and English approved records are required."
        (output_dir / "corpus_build_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        raise ValueError(json.dumps(summary, ensure_ascii=False))

    (output_dir / "corpus_id.txt").write_text("\n\n".join(accepted["id"]) + "\n", encoding="utf-8")
    (output_dir / "corpus_en.txt").write_text("\n\n".join(accepted["en"]) + "\n", encoding="utf-8")
    combined = []
    for language in ("id", "en"):
        combined.extend(accepted[language])
    (output_dir / "corpus.txt").write_text("\n\n".join(combined) + "\n", encoding="utf-8")
    summary["corpus_written"] = True
    summary["training_approved"] = True
    summary["corpus_sha256"] = {
        "corpus.txt": file_sha256(output_dir / "corpus.txt"),
        "corpus_id.txt": file_sha256(output_dir / "corpus_id.txt"),
        "corpus_en.txt": file_sha256(output_dir / "corpus_en.txt"),
    }
    (output_dir / "corpus_build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Manually approved JSONL records, never raw preflight candidates.")
    parser.add_argument("--approval-manifest", type=Path, required=True, help="Human-reviewed JSON manifest with per-source approval.")
    parser.add_argument("--out", type=Path, default=Path("training/data/approved"))
    args = parser.parse_args()
    print(json.dumps(build(args.input, args.approval_manifest, args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
