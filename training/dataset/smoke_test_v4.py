"""Reproducible, fail-closed 10-language DEX AI dataset smoke test.

This is a source-availability and screening test, NOT approval for model training.
All sources are pinned to immutable Hugging Face commit revisions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

VERSION = "DEX-DATASET-SMOKE-10-v4"
TARGET_LANGUAGES = ("id", "en", "ace", "jv", "su", "min", "bug", "ban", "bjn", "mad")
SAMPLES_PER_LANGUAGE = 25
MAX_SCAN_PER_LANGUAGE = 20_000
MIN_CHARS = 80
MIN_WORDS = 12
MIN_LETTER_RATIO = 0.55
MIN_LANGUAGE_CONFIDENCE = 0.80
DEFAULT_SEED = 20261213

# Immutable commit SHAs captured from the Hugging Face dataset API on 2026-12-13.
# "ban" is Balinese; "bjn" is Banjarese, matching the AksaraLLM dataset card.
SOURCE_SPECS = [
    {"language": "id", "dataset": "wikimedia/wikipedia", "config": "20231101.id",
     "split": "train", "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
     "expected_source": None, "declared_licenses": ["cc-by-sa-3.0", "gfdl"],
     "card_url": "https://huggingface.co/datasets/wikimedia/wikipedia"},
    {"language": "en", "dataset": "wikimedia/wikipedia", "config": "20231101.en",
     "split": "train", "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
     "expected_source": None, "declared_licenses": ["cc-by-sa-3.0", "gfdl"],
     "card_url": "https://huggingface.co/datasets/wikimedia/wikipedia"},
]
for _code in ("ace", "jv", "su", "min", "bug", "ban", "bjn", "mad"):
    SOURCE_SPECS.append({
        "language": _code,
        "dataset": "AksaraLLM/aksara-bahasa-daerah-v1",
        "config": _code,
        "split": "train",
        "revision": "2051152b49183533be2f35686acdd136fbf2f988",
        "expected_source": f"wikipedia-{_code}",
        "declared_licenses": ["cc-by-sa-4.0"],
        "card_url": "https://huggingface.co/datasets/AksaraLLM/aksara-bahasa-daerah-v1",
    })

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
CONTACT_CONTEXT_RE = re.compile(
    r"\b(?:tel(?:p)?|phone|mobile|hp|whatsapp|wa|hubungi|kontak|contact|call|sms)\b", re.I
)
WIKI_MARKUP_RE = re.compile(r"(?:\{\{|\}\}|\[\[|\]\]|</?(?:ref|gallery|table|tr|td|th)\b)", re.I)
GAMBLING_PROMO_RE = re.compile(
    r"\b(?:judi online|slot gacor|togel online|situs judi|casino online)\b", re.I
)
COMMERCIAL_CTA_RE = re.compile(
    r"\b(?:bonus deposit|daftar sekarang|klik di sini|klaim bonus|claim bonus|kode referral)\b", re.I
)
REPEATED_CHAR_RE = re.compile(r"(.)\1{9,}", re.S)


def clean_text(value: Any) -> str:
    """Conservatively normalize markup without inventing text."""
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFC", html.unescape(value))
    value = re.sub(r"<!--.*?-->", " ", value, flags=re.S)
    value = re.sub(r"<ref\b[^>]*>.*?</ref\s*>", " ", value, flags=re.I | re.S)
    value = re.sub(r"<br\s*/?>", " ", value, flags=re.I)
    value = re.sub(r"</?(?:p|div|span|li|ul|ol|h[1-6])\b[^>]*>", " ", value, flags=re.I)
    value = re.sub(r"<[^>]{1,300}>", " ", value)
    value = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]", r"\1", value)
    value = re.sub(r"\[(?:https?://\S+)\s+([^\]]+)\]", r"\1", value, flags=re.I)
    value = re.sub(r"={2,}\s*(.*?)\s*={2,}", r" \1. ", value)
    return re.sub(r"\s+", " ", value).strip()


def pii_reasons(text: str) -> list[str]:
    reasons = []
    if EMAIL_RE.search(text):
        reasons.append("possible_email")
    if CONTACT_CONTEXT_RE.search(text) and PHONE_RE.search(text):
        reasons.append("possible_phone_with_contact_context")
    return reasons


def quality_reasons(text: str) -> list[str]:
    """Return all automatic flags. Any flag excludes a row from the sample."""
    reasons: list[str] = []
    if not text:
        return ["not_text_or_empty"]
    if len(text) < MIN_CHARS:
        reasons.append("too_short")
    words = text.split()
    if len(words) < MIN_WORDS:
        reasons.append("too_few_words")
    if URL_RE.search(text):
        reasons.append("contains_url")
    if WIKI_MARKUP_RE.search(text):
        reasons.append("residual_wiki_markup")
    if len(words) >= MIN_WORDS:
        diversity = len({w.casefold() for w in words}) / len(words)
        if diversity < 0.35:
            reasons.append("low_word_diversity")
    if REPEATED_CHAR_RE.search(text):
        reasons.append("repeated_characters")
    non_space = [c for c in text if not c.isspace()]
    if non_space:
        letter_ratio = sum(unicodedata.category(c).startswith("L") for c in non_space) / len(non_space)
        if letter_ratio < MIN_LETTER_RATIO:
            reasons.append("low_letter_ratio")
    reasons.extend(pii_reasons(text))
    if GAMBLING_PROMO_RE.search(text) and COMMERCIAL_CTA_RE.search(text):
        reasons.append("possible_commercial_gambling_promotion")
    return sorted(set(reasons))


def normalized_fingerprint(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = "".join(c if c.isalnum() else " " for c in normalized)
    normalized = " ".join(normalized.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def redacted_preview(text: str, limit: int = 500) -> str:
    """Avoid copying detected contact details into the quarantine artifact."""
    preview = EMAIL_RE.sub("[EMAIL REDACTED]", text)
    if CONTACT_CONTEXT_RE.search(preview):
        preview = PHONE_RE.sub("[PHONE REDACTED]", preview)
    return preview[:limit]


def make_reservoir_sample(
    items: Iterable[dict[str, Any]], capacity: int, seed: int
) -> list[dict[str, Any]]:
    """Deterministic reservoir sampler; input iteration order is preserved."""
    if capacity < 1:
        raise ValueError("capacity must be at least 1")
    rng = random.Random(seed)
    reservoir: list[dict[str, Any]] = []
    seen = 0
    for item in items:
        seen += 1
        if len(reservoir) < capacity:
            reservoir.append(item)
        else:
            index = rng.randrange(seen)
            if index < capacity:
                reservoir[index] = item
    return reservoir


def validate_source_metadata(spec: dict[str, Any], api: Any) -> dict[str, Any]:
    """Verify the pinned repo revision and declared card license; not legal clearance."""
    info = api.dataset_info(spec["dataset"], revision=spec["revision"])
    actual_sha = getattr(info, "sha", None)
    if actual_sha != spec["revision"]:
        raise RuntimeError(
            f"Revision mismatch for {spec['dataset']}: expected {spec['revision']}, got {actual_sha}"
        )
    card = getattr(info, "card_data", None)
    if isinstance(card, dict):
        card_license = card.get("license")
    else:
        card_license = getattr(card, "license", None)
    if isinstance(card_license, (list, tuple)):
        license_text = " ".join(str(x) for x in card_license).casefold()
    else:
        license_text = str(card_license or "").casefold()
    if not license_text or not any(x.casefold() in license_text for x in spec["declared_licenses"]):
        raise RuntimeError(
            f"Dataset card license missing or changed for {spec['dataset']}: {card_license!r}"
        )
    return {
        "dataset": spec["dataset"],
        "revision": actual_sha,
        "card_license": card_license,
        "declared_license_match": True,
        "card_url": spec["card_url"],
        "legal_review": "PENDING: verify upstream attribution, share-alike, source-level rights, and intended use",
    }


def build_detector() -> Any:
    """Lingua is used only for Indonesian and English; regional languages need human review."""
    from lingua import Language, LanguageDetectorBuilder
    return LanguageDetectorBuilder.from_languages(
        Language.INDONESIAN, Language.ENGLISH
    ).build()


def detect_id_en(detector: Any, text: str, expected_code: str) -> tuple[bool, str, float | None]:
    from lingua import Language
    expected = {"id": Language.INDONESIAN, "en": Language.ENGLISH}[expected_code]
    scores = detector.compute_language_confidence_values(text)
    if not scores:
        return False, "undetermined", None
    top = scores[0]
    confidence = float(top.value)
    detected = top.language.name
    return top.language == expected and confidence >= MIN_LANGUAGE_CONFIDENCE, detected, confidence


def validate_output_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    errors = []
    seen_ids = set()
    for index, row in enumerate(records, start=1):
        required = ("language", "text", "dataset", "config", "revision", "sample_id")
        missing = [field for field in required if not row.get(field)]
        if missing:
            errors.append({"record": index, "error": "missing_fields", "fields": missing})
        if row.get("language") not in TARGET_LANGUAGES:
            errors.append({"record": index, "error": "unsupported_language"})
        if not isinstance(row.get("text"), str) or len(row.get("text", "")) < MIN_CHARS:
            errors.append({"record": index, "error": "invalid_text_length"})
        if row.get("sample_id") in seen_ids:
            errors.append({"record": index, "error": "duplicate_sample_id"})
        seen_ids.add(row.get("sample_id"))
        if row.get("human_review_status") != "PENDING":
            errors.append({"record": index, "error": "review_status_must_start_pending"})
    return errors


def evaluate_smoke_gate(
    counts_by_language: dict[str, int],
    source_errors: dict[str, str],
    validation_errors: list[dict[str, Any]],
    verified_repositories: set[str],
    required_repositories: set[str],
    target: int = SAMPLES_PER_LANGUAGE,
) -> dict[str, Any]:
    # This argument must be the actual number of rows written to samples.jsonl,
    # not the larger pool of eligible candidates scanned from each source.
    coverage = {lang: int(counts_by_language.get(lang, 0)) == target for lang in TARGET_LANGUAGES}
    all_coverage = all(coverage.values())
    metadata_ok = required_repositories.issubset(verified_repositories)
    passed = all_coverage and not source_errors and not validation_errors and metadata_ok
    return {
        "coverage_by_language": coverage,
        "all_10_languages_have_target_samples": all_coverage,
        "all_source_metadata_verified": metadata_ok,
        "no_source_errors": not bool(source_errors),
        "no_output_validation_errors": not bool(validation_errors),
        "smoke_test_passed": passed,
        "training_approved": False,
    }


def run_pipeline(
    output_dir: Path,
    samples_per_language: int = SAMPLES_PER_LANGUAGE,
    max_scan_per_language: int = MAX_SCAN_PER_LANGUAGE,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if samples_per_language < 1 or max_scan_per_language < samples_per_language:
        raise ValueError("Require samples_per_language >= 1 and max_scan_per_language >= samples_per_language")

    from datasets import load_dataset
    from huggingface_hub import HfApi

    output_dir.mkdir(parents=True, exist_ok=True)
    detector = build_detector()
    api = HfApi()
    metadata_cache: dict[str, dict[str, Any]] = {}
    source_errors: dict[str, str] = {}
    rejected_by_language: dict[str, Counter] = {}
    counts_by_language: dict[str, int] = {}
    scanned_by_language: dict[str, int] = {}
    samples: list[dict[str, Any]] = []
    quarantine_path = output_dir / "quarantine.jsonl"
    quarantine_total = 0
    global_fingerprints: set[str] = set()

    with quarantine_path.open("w", encoding="utf-8") as quarantine_file:
        for spec in SOURCE_SPECS:
            lang = spec["language"]
            rejected_by_language[lang] = Counter()
            counts_by_language[lang] = 0
            scanned_by_language[lang] = 0
            dataset_id = spec["dataset"]
            print(f"\n[{lang}] Verifikasi metadata dan pindai sampai {max_scan_per_language:,} baris...")

            try:
                if dataset_id not in metadata_cache:
                    metadata_cache[dataset_id] = validate_source_metadata(spec, api)
                dataset_meta = metadata_cache[dataset_id]
                # Both configurations of a repository must use the same pinned repository revision.
                if dataset_meta["revision"] != spec["revision"]:
                    raise RuntimeError("Repository revision inconsistent across configurations")

                stream = load_dataset(
                    dataset_id,
                    spec["config"],
                    split=spec["split"],
                    streaming=True,
                    revision=spec["revision"],
                )
                rng = random.Random(f"{seed}:{lang}")
                reservoir: list[dict[str, Any]] = []
                # One global set catches exact cross-language leakage as well as per-language duplicates.
                # It stores only SHA-256 digests, never the source text.
                eligible_seen = 0

                for row_number, row in enumerate(stream, start=1):
                    if row_number > max_scan_per_language:
                        break
                    scanned_by_language[lang] = row_number
                    raw_text = row.get("text") if isinstance(row, dict) else None
                    text_value = clean_text(raw_text)
                    reasons = quality_reasons(text_value)

                    row_source = row.get("source") if isinstance(row, dict) else None
                    if spec["expected_source"] and row_source and row_source != spec["expected_source"]:
                        reasons.append("source_metadata_mismatch")

                    detected_language = "human_review_required"
                    language_confidence = None
                    if not reasons and lang in ("id", "en"):
                        matches, detected_language, language_confidence = detect_id_en(detector, text_value, lang)
                        if not matches:
                            reasons.append("language_mismatch_or_low_confidence")

                    fingerprint = normalized_fingerprint(text_value) if text_value else ""
                    if not reasons and fingerprint in global_fingerprints:
                        reasons.append("duplicate_text")
                    if reasons:
                        reason_list = sorted(set(reasons))
                        for reason in reason_list:
                            rejected_by_language[lang][reason] += 1
                        quarantine_file.write(json.dumps({
                            "language": lang,
                            "dataset": dataset_id,
                            "config": spec["config"],
                            "revision": spec["revision"],
                            "row_number": row_number,
                            "reasons": reason_list,
                            "text_redacted_preview": redacted_preview(text_value),
                        }, ensure_ascii=False) + "\n")
                        quarantine_total += 1
                        continue

                    global_fingerprints.add(fingerprint)
                    eligible_seen += 1
                    item = {
                        "language": lang,
                        "text": text_value,
                        "dataset": dataset_id,
                        "config": spec["config"],
                        "split": spec["split"],
                        "revision": spec["revision"],
                        "source_record_id": row.get("id"),
                        "source_field": row_source,
                        "source_url": row.get("url"),
                        "title": row.get("title"),
                        "detected_language": detected_language,
                        "language_confidence": language_confidence,
                        "scan_row_number": row_number,
                        "sample_id": f"{lang}-{row_number}-{fingerprint[:12]}",
                        "human_review_status": "PENDING",
                        "human_review_notes": "",
                    }
                    if len(reservoir) < samples_per_language:
                        reservoir.append(item)
                    else:
                        replacement_index = rng.randrange(eligible_seen)
                        if replacement_index < samples_per_language:
                            reservoir[replacement_index] = item
                    counts_by_language[lang] += 1

                reservoir.sort(key=lambda item: item["scan_row_number"])
                samples.extend(reservoir)
                print(
                    f"  Dipindai {scanned_by_language[lang]:,}; kandidat lolos {counts_by_language[lang]:,}; "
                    f"sampel ditahan {len(reservoir)}/{samples_per_language}"
                )
            except Exception as exc:
                source_errors[lang] = f"{type(exc).__name__}: {str(exc)[:500]}"
                print(f"  GAGAL: {source_errors[lang]}")

    samples.sort(key=lambda item: (TARGET_LANGUAGES.index(item["language"]), item["scan_row_number"]))
    validation_errors = validate_output_records(samples)
    samples_path = output_dir / "samples.jsonl"
    with samples_path.open("w", encoding="utf-8") as output_file:
        for item in samples:
            output_file.write(json.dumps(item, ensure_ascii=False) + "\n")

    verified_repositories = set(metadata_cache)
    required_repositories = {spec["dataset"] for spec in SOURCE_SPECS}
    sampled_counts_by_language = {
        lang: sum(1 for row in samples if row["language"] == lang)
        for lang in TARGET_LANGUAGES
    }
    gate = evaluate_smoke_gate(
        sampled_counts_by_language, source_errors, validation_errors,
        verified_repositories, required_repositories, samples_per_language,
    )

    summary = {
        "version": VERSION,
        "seed": seed,
        "target_languages": list(TARGET_LANGUAGES),
        "samples_per_language_target": samples_per_language,
        "max_scan_per_language": max_scan_per_language,
        "candidate_rows_by_language": counts_by_language,
        "sampled_counts_by_language": sampled_counts_by_language,
        "scanned_rows_by_language": scanned_by_language,
        "sampled_rows_by_language": {
            lang: sum(1 for row in samples if row["language"] == lang)
            for lang in TARGET_LANGUAGES
        },
        "rejected_by_language_and_reason": {
            lang: dict(counter) for lang, counter in rejected_by_language.items()
        },
        "quarantine_records_written": quarantine_total,
        "source_metadata": list(metadata_cache.values()),
        "source_errors": source_errors,
        "output_validation_errors": validation_errors,
        "language_detection_policy": {
            "id": "Lingua top-language match and confidence >= 0.80",
            "en": "Lingua top-language match and confidence >= 0.80",
            "regional_languages": "No reliable automatic Lingua gate configured; human verification required",
        },
        "quality_policy": {
            "minimum_characters": MIN_CHARS,
            "minimum_whitespace_words": MIN_WORDS,
            "minimum_unicode_letter_ratio": MIN_LETTER_RATIO,
            "emails": "quarantined; redacted in quarantine preview",
            "phone_numbers": "quarantined only when contact context is also present; redacted in preview",
            "duplicates": "normalized SHA-256 fingerprint within each language stream",
            "gambling_promotion": "flagged only when gambling phrases and commercial CTA phrases both appear",
        },
        "outputs": {
            "samples": str(samples_path),
            "quarantine": str(quarantine_path),
            "manual_review_csv": str(output_dir / "manual_review.csv"),
            "summary": str(output_dir / "summary.json"),
        },
        "important_limitations": [
            "A passing smoke test proves only source availability, declared-card metadata checks, screening counts, and output structure.",
            "It does not prove that every regional-language sample is correctly labeled.",
            "A dataset card license is not proof that every upstream source item is cleared for the intended use.",
            "CC BY-SA/GFDL attribution and share-alike obligations require a separate legal/provenance review.",
            "Every sample remains pending human review; this notebook never approves data for model training.",
        ],
        **gate,
        "training_approved": False,
    }

    csv_fields = [
        "sample_id", "language", "dataset", "config", "source_record_id",
        "source_field", "source_url", "title", "text", "detected_language",
        "language_confidence", "human_review_status", "human_review_notes",
    ]
    with (output_dir / "manual_review.csv").open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(samples)

    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== DEX AI DATASET SMOKE TEST v4 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nSTATUS:", "LULUS UJI KETERSEDIAAN" if gate["smoke_test_passed"] else "BELUM LULUS — JANGAN LATIH MODEL")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/content/dex_ai_dataset_smoke_test_v4"))
    parser.add_argument("--samples-per-language", type=int, default=SAMPLES_PER_LANGUAGE)
    parser.add_argument("--max-scan-per-language", type=int, default=MAX_SCAN_PER_LANGUAGE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    report = run_pipeline(args.output_dir, args.samples_per_language, args.max_scan_per_language, args.seed)
    return 0 if report["smoke_test_passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
