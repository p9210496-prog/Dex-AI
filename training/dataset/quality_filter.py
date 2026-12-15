"""Conservative quality screening for verified multilingual corpus candidates.

This is a conservative content gate, not a declaration that data is safe or licensed.
It preserves every input row in either candidates.jsonl or quarantine.jsonl and
records reasons. Any mention of the blocked wagering topic is quarantined, even
when it appears in neutral, educational, or non-promotional prose.
"""
import argparse
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
CONTACT_CONTEXT_RE = re.compile(r"\b(?:tel(?:p)?\.?|phone|mobile|hp|whatsapp|wa|hubungi|kontak|contact|call|sms)\b", re.I)
# Strict topic exclusion: promotional and educational references are both rejected.
# Generic "slot" alone is excluded from this list because it has unrelated uses.
RESTRICTED_TOPIC_RE = re.compile(
    r"\b(?:judi|judol|berjudi|penjudi|perjudian|togel|lotere|lottery|"
    r"gambling|casino|kasino|poker|roulette|blackjack|sportsbook|"
    r"betting|taruhan|wager(?:ing)?|gacor|maxwin|jackpot)\b", re.I
)
RESTRICTED_COMPOUND_RE = re.compile(
    r"\b(?:judi\s*online|slot\s*(?:online|gacor)|togel\s*online|"
    r"situs\s*(?:judi|togel|slot)|casino\s*online|kasino\s*online|"
    r"poker\s*online|betting\s*online|taruhan\s*online)\b", re.I
)
RESTRICTED_COMPACT_TERMS = (
    "judi", "judol", "perjudian", "togel", "lotere", "lottery",
    "gambling", "casino", "kasino", "poker", "roulette", "blackjack",
    "sportsbook", "betting", "taruhan", "wagering", "gacor", "maxwin", "jackpot",
    "judionline", "slotonline", "slotgacor", "togelonline",
    "situsjudi", "situstogel", "situsslot", "casinoonline",
    "kasinoonline", "pokeronline", "bettingonline", "taruhanonline",
)
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")
SEO_RE = re.compile(
    r"\b(?:keyword|meta\s+description|artikel\s+terbaru|"
    r"baca\s+juga|klik\s+di\s+sini|search\s+engine)\b", re.I
)
WIKI_ARTIFACT_RE = re.compile(
    r"\b(?:edit\s+section|jump\s+to\s+navigation|"
    r"jump\s+to\s+search|citation\s+needed|"
    r"disambiguation|contents\s+\[hide\])\b", re.I
)
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = ZERO_WIDTH_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_restricted_content(text):
    """Block every mention of the prohibited wagering topic, regardless of intent."""
    normalized = normalize(text).casefold()
    if RESTRICTED_TOPIC_RE.search(normalized) or RESTRICTED_COMPOUND_RE.search(normalized):
        return True
    tokens = re.findall(r"[a-z0-9]+", normalized)
    # Join short adjacent tokens to catch punctuation/spacing obfuscation while
    # avoiding matches that cross ordinary word boundaries in normal prose.
    for size in range(1, 5):
        for start in range(0, len(tokens) - size + 1):
            if "".join(tokens[start:start + size]) in RESTRICTED_COMPACT_TERMS:
                return True
    return False


def inspect_row(record, min_chars=120, min_words=20):
    """Inspect either a dataset row mapping or a plain text string.

    Dataset-level validators commonly pass mappings; the Tier 1 streaming
    importer already extracts the text before calling this function. Accept
    both forms so the shared quality gate has one explicit, tested contract.
    """
    if isinstance(record, str):
        raw_text = record
    elif isinstance(record, Mapping):
        raw_text = record.get("text", "")
    else:
        raw_text = ""
    text = normalize(raw_text)
    reasons = []
    if not isinstance(record, (str, Mapping)):
        reasons.append("invalid_row_shape")
    words = WORD_RE.findall(text)
    if len(text) < min_chars:
        reasons.append("too_short_chars")
    if len(words) < min_words:
        reasons.append("too_few_words")
    if URL_RE.search(text):
        reasons.append("contains_url")
    has_email = bool(EMAIL_RE.search(text))
    has_contextual_phone = bool(PHONE_RE.search(text) and CONTACT_CONTEXT_RE.search(text))
    if has_email or has_contextual_phone:
        reasons.append("possible_personal_contact")
    if contains_restricted_content(text):
        reasons.append("restricted_topic_content")
    if SEO_RE.search(text):
        reasons.append("possible_seo_or_keyword_spam")
    if WIKI_ARTIFACT_RE.search(text):
        reasons.append("navigation_or_wiki_artifact")
    letters = sum(ch.isalpha() for ch in text)
    if text and letters / len(text) < 0.55:
        reasons.append("low_letter_ratio")
    if len(words) >= 20:
        unique_ratio = len({w.casefold() for w in words}) / len(words)
        if unique_ratio < 0.28:
            reasons.append("high_word_repetition")
    if re.search(r"(.)\1{7,}", text, re.I):
        reasons.append("character_repetition")
    return text, sorted(set(reasons))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("training/data/verified/verified.jsonl"))
    p.add_argument("--out", type=Path, default=Path("training/data/quality"))
    p.add_argument("--min-chars", type=int, default=120)
    p.add_argument("--min-words", type=int, default=20)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts = Counter()
    lang_counts = Counter()
    total = 0
    with a.input.open(encoding="utf-8") as src, \
         (a.out / "candidates.jsonl").open("w", encoding="utf-8") as good, \
         (a.out / "quarantine.jsonl").open("w", encoding="utf-8") as bad:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
                text, reasons = inspect_row(row, a.min_chars, a.min_words)
                key = re.sub(r"\W+", " ", text.casefold()).strip()
                if key in seen:
                    reasons.append("duplicate")
                else:
                    seen.add(key)
                target = bad if reasons else good
                if reasons:
                    for reason in reasons:
                        counts[reason] += 1
                else:
                    lang_counts[str(row.get("language", "unknown"))] += 1
                result = dict(row)
                result["text"] = text
                result["quality_status"] = "quarantine" if reasons else "candidate"
                result["quality_reasons"] = sorted(set(reasons))
                result["input_line"] = line_no
                target.write(json.dumps(result, ensure_ascii=False) + "\n")
            except Exception as exc:
                counts["invalid_json"] += 1
                bad.write(json.dumps({
                    "input_line": line_no,
                    "quality_status": "quarantine",
                    "quality_reasons": ["invalid_json"],
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                    "raw": line[:2000],
                }, ensure_ascii=False) + "\n")
    report = {
        "input_rows": total,
        "candidate_rows_by_language": dict(lang_counts),
        "quarantined_rows_by_reason": dict(counts),
        "candidate_file": str(a.out / "candidates.jsonl"),
        "quarantine_file": str(a.out / "quarantine.jsonl"),
        "training_approved": False,
        "warning": "Candidates still require manual review, source-license/provenance checks, deduplication review, and privacy/safety review. Nothing is deleted.",
    }
    (a.out / "quality_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
