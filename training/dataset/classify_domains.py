"""Non-destructive heuristic domain tagging for corpus review.

Labels are sampling hints, not quality or licensing decisions. Original rows are
preserved and every output remains unapproved for training.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

PATTERNS = {
    "gambling_spam": re.compile(
        r"\b(?:judi\s+online|situs\s+judi|slot\s+(?:online|gacor)|"
        r"togel\s+online|poker\s+online|casino\s+online|betting\s+online)\b", re.I),
    "financial_spam": re.compile(
        r"\b(?:iq\s*option|binary\s+option|pasti\s+profit|"
        r"rahasia\s+sukses\s+trading|bonus\s+deposit|daftar\s+sekarang)\b", re.I),
    "government_legal": re.compile(
        r"\b(?:peraturan\s+(?:bupati|daerah|pemerintah)|keputusan\s+bupati|"
        r"undang[- ]undang|lembaran\s+negara|dengan\s+rahmat\s+tuhan|"
        r"mengingat\s*:|menimbang\s*:|memutuskan\s*:|peraturan\s+daerah)\b", re.I),
    "news": re.compile(
        r"(?:\\(ANTARA\\)|\\b(?:menurut\\s+laporan|usai\\s+pertandingan|"
        r"dilansir\\s+dari|kantor\\s+berita|dalam\\s+konferensi\\s+pers)\\b|"
        r"\\bkata\\s+[A-Z][a-z]+(?:\\s+[A-Z][a-z]+){0,3},?\\s*"
        r"(?:Senin|Selasa|Rabu|Kamis|Jumat|Sabtu|Minggu)\\b)", re.I),
    "literature": re.compile(
        r"\b(?:project\s+gutenberg|chapter\s+\d+|bab\s+\d+|"
        r"once\s+upon\s+a\s+time|enter\s+[A-Z][a-z]+|"
        r"act\s+[ivx]+|scene\s+[ivx]+)\b", re.I),
    "religious_text": re.compile(
        r"\b(?:the\s+LORD\s+spake|children\s+of\s+Israel|"
        r"thus\s+saith\s+the\s+LORD|Moses\s+and\s+Aaron|"
        r"firman\s+Tuhan|Alkitab)\b", re.I),
    "encyclopedia": re.compile(
        r"\b(?:merupakan\s+(?:ibu\s+kota|negara|kota)|terletak\s+di|"
        r"dikenal\s+sebagai|populasi|wilayah\s+metropolitan|"
        r"adalah\s+(?:seorang\s+)?(?:politisi|presiden|tokoh|legenda))\b", re.I),
    "history_reference": re.compile(
        r"\b(?:perjanjian\s+[A-Z][a-z]+|ditandatangani\s+oleh|"
        r"abad\s+ke[- ]\d+|\d{4}\s*[-–]\s*\d{4}|daftar\s+tokoh)\b", re.I),
    "marketing_spam": re.compile(
        r"\b(?:pemasaran\s+internet\s+terbaik|beli\s+sistem\s+manajemen\s+konten|"
        r"pelanggan\s+potensial\s+dan\s+penggemar\s+setia)\b", re.I),
}

# Conservative structural signals: require multiple independent cues so that
# a single generic phrase (e.g. "terletak di") cannot classify a news story.
REFERENCE_HEADING_RE = re.compile(
    r"\b(?:sejarah|geografi|demografi|kehidupan\s+awal|karier|biografi|"
    r"pemerintahan|budaya|pendidikan|ekonomi|etimologi|daftar\s+kota|"
    r"pranala\s+luar|lihat\s+pula)\b", re.I)
DEFINITION_OPEN_RE = re.compile(
    r"^\s*[A-ZÀ-ÖØ-Þ0-9][^.!?]{1,100}\s+(?:adalah|merupakan)\s+", re.I)
REFERENCE_FACT_RE = re.compile(
    r"\b(?:ibu\s+kota|provinsi|kabupaten|kecamatan|penduduk|berpenduduk|"
    r"lahir\s+pada|meninggal\s+pada|dilahirkan|dikenal\s+dengan\s+nama|"
    r"terletak\s+di|berbatasan\s+dengan|luas\s+wilayah|abad\s+ke[- ]\d+)\b", re.I)
LIST_ARTIFACT_RE = re.compile(r"\b(?:lihat\s+pula|pranala\s+luar|daftar\s+munisipalitas)\b", re.I)


def is_encyclopedia_reference(text):
    text = text or ""
    signals = sum((
        bool(DEFINITION_OPEN_RE.search(text[:350])),
        bool(REFERENCE_HEADING_RE.search(text)),
        bool(REFERENCE_FACT_RE.search(text)),
        bool(LIST_ARTIFACT_RE.search(text)),
    ))
    return signals >= 2


def classify(text, metadata=None):
    text = text or ""
    metadata_text = json.dumps(metadata or {}, ensure_ascii=False)
    combined = text + " " + metadata_text

    # Strong promotional signals take precedence over topic words in noisy mixes.
    for label in ("gambling_spam", "financial_spam", "marketing_spam"):
        if PATTERNS[label].search(combined):
            return label

    # News markers take precedence over generic encyclopedia-style vocabulary.
    if PATTERNS["news"].search(text):
        return "news"

    if is_encyclopedia_reference(text) or PATTERNS["encyclopedia"].search(text):
        return "encyclopedia_reference"

    labels = [name for name, pattern in PATTERNS.items()
              if name not in {"gambling_spam", "financial_spam", "marketing_spam", "news"}
              and pattern.search(combined)]
    if len(labels) > 1:
        return "mixed_or_uncertain"
    if labels:
        return labels[0]
    return "general_or_unclassified"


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
            label = classify(row.get("text", ""), row)
            row["domain_category"] = label
            counts[label] += 1
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "input_file": str(args.input),
        "output_file": str(output),
        "rows_by_domain": dict(counts),
        "training_approved": False,
        "warning": "Heuristic labels are sampling hints only; manually review labels and source licenses before training.",
    }
    (args.out / "domain_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
