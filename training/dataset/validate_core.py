"""Validate Indonesian and English text before considering it for DEX AI training."""
import argparse, json, re, unicodedata
from collections import Counter
from pathlib import Path
from datasets import load_dataset
from lingua import Language, LanguageDetectorBuilder

LANGUAGES = {"id": Language.INDONESIAN, "en": Language.ENGLISH}
DETECTOR = LanguageDetectorBuilder.from_languages(*LANGUAGES.values()).build()

def normalize(value):
    if not isinstance(value, str): return ""
    value = unicodedata.normalize("NFC", value)
    value = re.sub(r"<[^>]{1,300}>", " ", value)
    return re.sub(r"\s+", " ", value).strip()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("training/dataset/sources.core.json"))
    p.add_argument("--out", type=Path, default=Path("training/data/verified"))
    p.add_argument("--min-confidence", type=float, default=0.80)
    p.add_argument("--min-chars", type=int, default=120)
    p.add_argument("--min-words", type=int, default=20)
    p.add_argument("--max-per-language", type=int, default=20000)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    seen, counts, rejected, errors = set(), Counter(), Counter(), {}
    with (a.out / "verified.jsonl").open("w", encoding="utf-8") as out:
        for src in cfg["sources"]:
            lang = src["language"]
            if lang not in LANGUAGES: raise ValueError(f"Unsupported language: {lang}")
            try:
                ds = load_dataset(src["dataset"], split=src["split"], streaming=True)
                for row in ds:
                    text = normalize(row.get(src["text_column"]))
                    if len(text) < a.min_chars or len(text.split()) < a.min_words:
                        rejected[f"{lang}:too_short"] += 1; continue
                    if re.search(r"https?://\S+|www\.\S+", text, re.I):
                        rejected[f"{lang}:url"] += 1; continue
                    scores = DETECTOR.compute_language_confidence_values(text)
                    if not scores or scores[0].language != LANGUAGES[lang] or scores[0].value < a.min_confidence:
                        rejected[f"{lang}:language_mismatch_or_low_confidence"] += 1; continue
                    key = re.sub(r"\W+", " ", text.casefold()).strip()
                    if key in seen:
                        rejected[f"{lang}:duplicate"] += 1; continue
                    seen.add(key)
                    out.write(json.dumps({"language":lang,"text":text,"source":src["dataset"],
                        "detected_language":scores[0].language.name,
                        "language_confidence":round(float(scores[0].value),4)},ensure_ascii=False)+"\n")
                    counts[lang] += 1
                    if a.max_per_language > 0 and counts[lang] >= a.max_per_language: break
            except Exception as exc:
                errors[lang] = f"{type(exc).__name__}: {str(exc)[:500]}"
    report = {"counts_by_language":dict(counts),"rejected_by_reason":dict(rejected),
      "source_errors":errors,"minimum_confidence":a.min_confidence,
      "both_languages_have_data":all(counts.get(k,0)>0 for k in LANGUAGES),
      "warning":"Language detection is a heuristic. Manually inspect samples and verify source licenses before training."}
    (a.out/"validation_summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__ == "__main__": main()
