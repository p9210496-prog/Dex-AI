"""Small, auditable Tier 1 importer for DEX AI.

This is intentionally a bounded preflight importer. It streams selected sources,
separates pretraining text from chat examples, keeps provenance/license metadata,
and quarantines rows that fail rights, language, or conservative quality checks.
It does not train a model and never sets training_approved=True.
"""
import argparse
import hashlib
import json
import re
import traceback
import unicodedata
from collections.abc import Mapping
from collections import Counter
from datetime import date, datetime
from pathlib import Path

from license_filter import classify_row
from quality_filter import inspect_row

LANG_CODES = {"id": "INDONESIAN", "en": "ENGLISH"}
GAMBLING_CTA_RE = re.compile(
    r"\b(?:slot\s+gacor|maxwin|rtp\s+live|togel\s+online|judi\s+online|"
    r"deposit\s+pulsa|link\s+alternatif)\b", re.I
)


def get_path(row, dotted_path):
    value = row
    for part in str(dotted_path or "").split("."):
        if not part:
            return None
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def normalize_text(value):
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFC", value)
    value = re.sub(r"<[^>]{1,300}>", " ", value)
    value = value.replace("\x00", " ")
    return re.sub(r"\s+", " ", value).strip()


def language_from_row(row, source, detector):
    fixed = source.get("language")
    if fixed in {"id", "en"}:
        return fixed, "configured"
    column = source.get("language_column")
    if column:
        value = str(row.get(column) or "").strip().casefold()
        for code, labels in source.get("language_values", {}).items():
            if value in {x.casefold() for x in labels}:
                return code, "metadata"
        if value in {"id", "en"}:
            return value, "metadata"
        return None, "unsupported_language_label"
    strategy = source.get("language_strategy")
    if strategy == "detect_id_en":
        text = normalize_text(row.get(source.get("text_column", "text")))
        scores = detector.compute_language_confidence_values(text)
        if not scores:
            return None, "language_not_detected"
        name = scores[0].language.name.casefold()
        confidence = float(scores[0].value)
        if confidence < 0.80:
            return None, "language_confidence_below_0.80"
        if name == "indonesian":
            return "id", "lingua"
        if name == "english":
            return "en", "lingua"
        return None, "not_indonesian_or_english"
    return None, "language_rule_missing"


def _rights_row(row, source, source_url, license_value):
    result = {
        "dataset_source": source["dataset"],
        "rights_basis": source.get("rights_basis"),
        "source_url": source_url,
    }
    if license_value is not None:
        result["license"] = license_value
    elif source.get("licenses"):
        result["licenses"] = source["licenses"]
    return result


PROVENANCE_FIELDS = (
    "id", "source", "created", "added", "wikiname", "page_id", "in_language",
    "date_modified", "category", "annotation_type", "created_date",
    "review_count", "review_result", "rank", "message_tree_id", "tree_state",
    "dataset_name", "sub_dataset_name", "task_type", "template_id",
    "language", "script", "split",
)


def _json_safe(value):
    """Convert dataset metadata values into JSON-serializable primitives."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    # Handle NumPy/PyArrow scalar wrappers without importing heavy optional packages.
    scalar = getattr(value, "item", None)
    if callable(scalar):
        try:
            return _json_safe(scalar())
        except (TypeError, ValueError):
            pass
    return str(value)


def _source_metadata(row):
    """Retain a small allowlist of public attribution/provenance fields only."""
    result = {key: row[key] for key in PROVENANCE_FIELDS if key in row and row[key] is not None}
    nested = row.get("metadata")
    if isinstance(nested, Mapping):
        for key in ("authors", "wiki", "provenance", "namespace", "license", "title", "url"):
            if key in nested and nested[key] is not None:
                result[key] = nested[key]
    return _json_safe(result)


def _record_metadata(row, source, source_url, license_value, language, language_method, text):
    metadata = {
        "language": language,
        "text": text,
        "dataset_source": source["dataset"],
        "dataset_config": source.get("config") or "default",
        "dataset_split": source.get("split", "train"),
        "source_id": source["source_id"],
        "source_url": source_url,
        "license_source_url": source.get("dataset_card_url"),
        "dataset_revision": source.get("_resolved_revision") or source.get("revision") or "unresolved",
        "license": license_value if license_value is not None else source.get("licenses"),
        "rights_basis": source.get("rights_basis"),
        "rights_review_status": "pending",
        "manual_rights_review_required": True,
        "language_detection": language_method,
    }
    source_metadata = _source_metadata(row)
    if source_metadata:
        metadata["source_metadata"] = source_metadata
    record_id = row.get("id") or row.get("message_id") or row.get("identifier")
    if record_id is not None:
        metadata["source_record_id"] = str(record_id)[:300]
    title = row.get("title")
    if title:
        metadata["source_title"] = str(title)[:500]
    return metadata


def _verify_text_language(text, expected_language, detector, threshold=0.80):
    if not detector or expected_language not in {"id", "en"}:
        return False, "language_detector_unavailable"
    scores = detector.compute_language_confidence_values(text)
    if not scores:
        return False, "language_not_detected"
    expected_name = LANG_CODES[expected_language].casefold()
    observed_name = scores[0].language.name.casefold()
    confidence = float(scores[0].value)
    if observed_name != expected_name:
        return False, "language_mismatch"
    if confidence < threshold:
        return False, "language_confidence_below_0.80"
    return True, "metadata_plus_lingua"


def matches_source_filters(row, source):
    """Apply explicit source-specific filters before quality checks."""
    filter_path = source.get("filter_path")
    allowed_values = source.get("allowed_values")
    if not filter_path or not allowed_values:
        return True
    value = get_path(row, filter_path)
    return str(value) in {str(item) for item in allowed_values}


def source_target_languages(source):
    """Return languages that this source can contribute, using its config."""
    fixed_language = source.get("language")
    if fixed_language in LANG_CODES:
        return (fixed_language,)
    configured_values = source.get("language_values")
    if isinstance(configured_values, Mapping):
        configured = tuple(sorted(set(configured_values).intersection(LANG_CODES)))
        if configured:
            return configured
    if source.get("language_strategy") == "detect_id_en":
        return ("id", "en")
    if source.get("language_column"):
        return ("id", "en")
    return ("id", "en")


def language_quota_met(accepted_by_language, target_languages, limit_per_language):
    """True only when every language available from this source reached its quota."""
    return bool(target_languages) and all(
        accepted_by_language[language] >= limit_per_language
        for language in target_languages
    )


def build_oasst_context(message_map, parent_id, expected_language):
    """Rebuild the complete parent chain, oldest first, for a multi-turn prompt."""
    chain = []
    visited = set()
    current_id = parent_id
    while current_id and current_id not in visited:
        visited.add(current_id)
        node = message_map.get(current_id)
        if not node:
            break
        node_language = str(node.get("lang") or "").casefold()
        if node_language != expected_language:
            return ""
        role = node.get("role")
        if role not in {"prompter", "assistant"}:
            return ""
        text = normalize_text(node.get("text"))
        if text:
            label = "User" if role == "prompter" else "Assistant"
            chain.append(f"{label}: {text}")
        current_id = node.get("parent_id")
    chain.reverse()
    return "\n".join(chain)


def _fingerprint(text):
    canonical = re.sub(r"\W+", " ", text.casefold()).strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_gambling_promo(text):
    # A term alone is not enough; require an explicit commercial call-to-action.
    commercial = re.search(
        r"\b(?:daftar|deposit|bonus|withdraw|login|klaim|register|claim|"
        r"link\s+alternatif|main\s+sekarang)\b", text, re.I
    )
    return bool(GAMBLING_CTA_RE.search(text) and commercial)


def build_pretrain_record(row, source, detector):
    text = normalize_text(get_path(row, source.get("text_column", "text")))
    language, language_method = language_from_row(row, source, detector)
    if source.get("source_url_column"):
        source_url = row.get(source["source_url_column"])
    else:
        source_url = get_path(row, source.get("source_url_path"))
    if source.get("license_column"):
        license_value = row.get(source["license_column"])
    else:
        license_value = get_path(row, source.get("license_path"))
    rights = _rights_row(row, source, source_url, license_value)
    rights["licenses"] = source.get("licenses") if license_value is None else rights.get("licenses")
    category, reasons = classify_row(rights, "sharealike")
    if language in {"id", "en"} and source.get("verify_language"):
        valid_language, language_reason = _verify_text_language(text, language, detector)
        if not valid_language:
            reasons.append(language_reason)
    record = _record_metadata(row, source, source_url, license_value, language, language_method, text)
    record["rights_category"] = category or "unknown"
    return record, sorted(set(reasons)), language


def build_chat_record(row, source, detector, language=None, prompt=None, answer=None, record_id=None):
    if language is None:
        language, language_method = language_from_row(row, source, detector)
    else:
        language_method = "dataset_metadata"
    prompt = normalize_text(prompt if prompt is not None else row.get(source.get("input_column", "")))
    answer = normalize_text(answer if answer is not None else row.get(source.get("output_column", "")))
    combined = (prompt + " " + answer).strip()
    source_url = row.get(source.get("source_url_column", "")) or source.get("source_url")
    license_value = row.get(source.get("license_column", "")) if source.get("license_column") else None
    rights = _rights_row(row, source, source_url, license_value)
    if license_value is None and source.get("licenses"):
        rights["licenses"] = source["licenses"]
    category, reasons = classify_row(rights, "sharealike")
    record = {
        "language": language,
        "instruction": prompt,
        "output": answer,
        "dataset_source": source["dataset"],
        "dataset_config": source.get("config") or "default",
        "dataset_split": source.get("split", "train"),
        "source_id": source["source_id"],
        "source_url": source_url,
        "license_source_url": source.get("dataset_card_url"),
        "dataset_revision": source.get("_resolved_revision") or source.get("revision") or "unresolved",
        "license": license_value if license_value is not None else source.get("licenses"),
        "rights_basis": source.get("rights_basis"),
        "rights_review_status": "pending",
        "manual_rights_review_required": True,
        "language_detection": language_method,
        "rights_category": category or "unknown",
    }
    source_metadata = _source_metadata(row)
    if source_metadata:
        record["source_metadata"] = source_metadata
    if record_id is not None:
        record["source_record_id"] = str(record_id)[:300]
    if not prompt:
        reasons.append("empty_instruction")
    if not answer:
        reasons.append("empty_response")
    if language in {"id", "en"} and source.get("verify_language"):
        valid_language, language_reason = _verify_text_language(combined, language, detector)
        if not valid_language:
            reasons.append(language_reason)
    return record, sorted(set(reasons)), language, combined


def _load_stream(source):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    revision = source.get("revision")
    if not revision:
        # Resolve the moving default branch once, then stream the immutable SHA.
        revision = HfApi().dataset_info(source["dataset"]).sha
    args = {
        "path": source["dataset"],
        "split": source.get("split", "train"),
        "streaming": True,
        "revision": revision,
    }
    if source.get("config"):
        args["name"] = source["config"]
    return load_dataset(**args), revision


def _make_detector():
    from lingua import Language, LanguageDetectorBuilder
    return LanguageDetectorBuilder.from_languages(
        Language.INDONESIAN, Language.ENGLISH
    ).build()


def run(config_path, out_dir, limit_per_source=50, max_scan_per_source=20000,
        min_chars=120, min_words=20):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detector = _make_detector()
    seen = set()
    counts = Counter()
    language_counts = Counter()
    quarantined = Counter()
    source_reports = []
    pretrain_path = out_dir / "pretrain_tier1_candidates.jsonl"
    chat_path = out_dir / "chat_tier1_candidates.jsonl"
    quarantine_path = out_dir / "tier1_quarantine.jsonl"

    with pretrain_path.open("w", encoding="utf-8") as pretrain, \
         chat_path.open("w", encoding="utf-8") as chat, \
         quarantine_path.open("w", encoding="utf-8") as quarantine:
        for source in config["active_sources"]:
            scanned = accepted = 0
            rejected = Counter()
            accepted_by_language = Counter()
            target_languages = source_target_languages(source)
            try:
                ds, revision = _load_stream(source)
                source = {**source, "_resolved_revision": revision}
                task = source["task"]
                if task == "chat_tree":
                    message_map = {}
                    for row in ds:
                        if scanned >= max_scan_per_source:
                            break
                        scanned += 1
                        if not isinstance(row, Mapping):
                            rejected["row_not_mapping"] += 1
                            quarantine.write(json.dumps({
                                "source_id": source["source_id"],
                                "record_shape": type(row).__name__,
                                "record_preview": str(row)[:500],
                                "reasons": ["row_not_mapping"],
                            }, ensure_ascii=False) + "\n")
                            continue
                        if row.get(source.get("deleted_column", "deleted")):
                            continue
                        if source.get("require_review_result") and row.get(source.get("review_result_column", "review_result")) is not True:
                            continue
                        lang_raw = str(row.get(source["language_column"]) or "").casefold()
                        language = "id" if lang_raw == "id" else "en" if lang_raw == "en" else None
                        if language is None:
                            continue
                        if accepted_by_language[language] >= limit_per_source:
                            continue
                        role = row.get(source["role_column"])
                        message_id = row.get(source["message_id_column"])
                        if role == "prompter":
                            message_map[message_id] = row
                            continue
                        if role != "assistant":
                            continue
                        rank_column = source.get("rank_column")
                        rank = row.get(rank_column) if rank_column else None
                        if rank_column and rank != 0:
                            continue
                        prompt_context = build_oasst_context(
                            message_map,
                            row.get(source["parent_id_column"]),
                            language,
                        )
                        if not prompt_context:
                            continue
                        rec, reasons, lang, combined = build_chat_record(
                            row, source, detector, language=language,
                            prompt=prompt_context,
                            answer=row.get(source["text_column"]),
                            record_id=f"{row.get(source['parent_id_column'])}:{message_id}"
                        )
                        _, q_reasons = inspect_row(combined, min_chars, min_words)
                        reasons = sorted(set(reasons + q_reasons))
                        if _is_gambling_promo(combined):
                            reasons.append("likely_gambling_promotion")
                        fp = _fingerprint(combined)
                        if fp in seen:
                            reasons.append("duplicate")
                        if reasons:
                            quarantine.write(json.dumps({"source_id":source["source_id"],"record":rec,"reasons":sorted(set(reasons))},ensure_ascii=False)+"\n")
                            rejected.update(set(reasons))
                        else:
                            seen.add(fp)
                            chat.write(json.dumps(rec,ensure_ascii=False)+"\n")
                            accepted += 1
                            accepted_by_language[lang] += 1
                            language_counts[lang] += 1
                        message_map[message_id] = row
                        if language_quota_met(accepted_by_language, target_languages, limit_per_source):
                            break
                else:
                    for row in ds:
                        if scanned >= max_scan_per_source:
                            break
                        scanned += 1
                        if not isinstance(row, Mapping):
                            rejected["row_not_mapping"] += 1
                            quarantine.write(json.dumps({
                                "source_id": source["source_id"],
                                "record_shape": type(row).__name__,
                                "record_preview": str(row)[:500],
                                "reasons": ["row_not_mapping"],
                            }, ensure_ascii=False) + "\n")
                            continue
                        if not matches_source_filters(row, source):
                            rejected[source.get("filter_reason", "source_filter_excluded")] += 1
                            continue
                        if task == "pretrain":
                            rec, reasons, language = build_pretrain_record(row, source, detector)
                            text_value = rec["text"]
                            if language not in {"id", "en"}:
                                reasons.append("language_not_id_or_en")
                        elif task in {"chat_qa", "chat_instruction"}:
                            language, _ = language_from_row(row, source, detector)
                            if language not in {"id", "en"}:
                                rejected["language_not_id_or_en"] += 1
                                continue
                            if task == "chat_qa":
                                rec, reasons, language, text_value = build_chat_record(
                                    row, source, detector, language=language,
                                    prompt=row.get(source["input_column"]),
                                    answer=row.get(source["output_column"]),
                                    record_id=f"{source['source_id']}:{scanned}"
                                )
                            else:
                                context = normalize_text(row.get(source.get("context_column", "")))
                                instruction = normalize_text(row.get(source["input_column"]))
                                prompt = (instruction + "\n\nContext:\n" + context).strip() if context else instruction
                                rec, reasons, language, text_value = build_chat_record(
                                    row, source, detector, language=language,
                                    prompt=prompt, answer=row.get(source["output_column"]),
                                    record_id=f"{source['source_id']}:{scanned}"
                                )
                        else:
                            rejected["unsupported_task"] += 1
                            break

                        if language in target_languages and accepted_by_language[language] >= limit_per_source:
                            continue
                        _, quality_reasons = inspect_row(text_value, min_chars, min_words)
                        reasons = sorted(set(reasons + quality_reasons))
                        if _is_gambling_promo(text_value):
                            reasons.append("likely_gambling_promotion")
                        fp = _fingerprint(text_value)
                        if fp in seen:
                            reasons.append("duplicate")
                        if reasons:
                            quarantine.write(json.dumps({"source_id":source["source_id"],"record":rec,"reasons":sorted(set(reasons))},ensure_ascii=False)+"\n")
                            rejected.update(set(reasons))
                        else:
                            seen.add(fp)
                            target = pretrain if task == "pretrain" else chat
                            target.write(json.dumps(rec,ensure_ascii=False)+"\n")
                            accepted += 1
                            accepted_by_language[language] += 1
                            language_counts[language] += 1
                        if language_quota_met(accepted_by_language, target_languages, limit_per_source):
                            break
                counts[source["source_id"]] += accepted
                quarantined.update(rejected)
                source_reports.append({
                    "source_id":source["source_id"],"dataset":source["dataset"],
                    "config":source.get("config") or "default","task":source["task"],
                    "scanned":scanned,"accepted_candidates":accepted,
                    "accepted_candidates_by_language":dict(accepted_by_language),
                    "target_languages":list(target_languages),
                    "per_language_quota":limit_per_source,
                    "quota_met":language_quota_met(accepted_by_language, target_languages, limit_per_source),
                    "revision":revision,
                    "quarantined_by_reason":dict(rejected),"status":"completed"
                })
            except Exception as exc:
                source_reports.append({
                    "source_id":source["source_id"],"dataset":source["dataset"],
                    "config":source.get("config") or "default","task":source["task"],
                    "scanned":scanned,"accepted_candidates":accepted,
                    "revision":source.get("_resolved_revision"),
                    "status":"source_error",
                    "error":f"{type(exc).__name__}: {str(exc)[:500]}",
                    "error_traceback":traceback.format_exc(limit=12),
                })
    report = {
        "source_reports":source_reports,
        "candidate_rows_by_source":dict(counts),
        "candidate_rows_by_language":dict(language_counts),
        "quarantined_by_reason":dict(quarantined),
        "pretrain_file":str(pretrain_path),
        "chat_file":str(chat_path),
        "quarantine_file":str(quarantine_path),
        "deferred_sources":config.get("deferred_sources",[]),
        "training_approved":False,
        "warning":"These are candidates only. Review source licenses, attribution/share-alike duties, language, quality, privacy, safety, and provenance before training. A successful import does not establish legal clearance."
    }
    (out_dir/"tier1_import_summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="training/dataset/sources.tier1.json")
    parser.add_argument("--out", default="training/data/tier1_preflight")
    parser.add_argument("--limit-per-source", type=int, default=50)
    parser.add_argument("--max-scan-per-source", type=int, default=20000)
    parser.add_argument("--min-chars", type=int, default=120)
    parser.add_argument("--min-words", type=int, default=20)
    args = parser.parse_args()
    if args.limit_per_source < 1 or args.max_scan_per_source < 1:
        parser.error("limits must be positive")
    run(args.config,args.out,args.limit_per_source,args.max_scan_per_source,args.min_chars,args.min_words)


if __name__ == "__main__":
    main()
