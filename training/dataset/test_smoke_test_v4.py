import unittest

from smoke_test_v4 import (
    DEFAULT_SEED,
    SOURCE_SPECS,
    TARGET_LANGUAGES,
    clean_text,
    evaluate_smoke_gate,
    make_reservoir_sample,
    normalized_fingerprint,
    quality_reasons,
    redacted_preview,
    validate_output_records,
)


def good_text():
    return (
        "Bahasa ini digunakan dalam kehidupan masyarakat setempat. "
        "Artikel menjelaskan sejarah, budaya, pendidikan, dan lingkungan. "
        "Informasi disusun dengan kalimat yang lengkap dan mudah dipahami."
    )


class SmokeTestV4Tests(unittest.TestCase):
    def test_config_has_exactly_ten_unique_language_codes(self):
        self.assertEqual(len(TARGET_LANGUAGES), 10)
        self.assertEqual(len(set(TARGET_LANGUAGES)), 10)
        self.assertEqual({item["language"] for item in SOURCE_SPECS}, set(TARGET_LANGUAGES))

    def test_ban_and_bjn_are_not_swapped(self):
        configs = {item["language"]: item["config"] for item in SOURCE_SPECS}
        self.assertEqual(configs["ban"], "ban")
        self.assertEqual(configs["bjn"], "bjn")

    def test_all_sources_are_pinned_to_full_commit_shas(self):
        for item in SOURCE_SPECS:
            self.assertRegex(item["revision"], r"^[0-9a-f]{40}$")

    def test_clean_text_handles_html_entities_and_wiki_links(self):
        cleaned = clean_text("<p>Bahasa &amp; budaya<br/>[[target|masyarakat]]</p>")
        self.assertEqual(cleaned, "Bahasa & budaya masyarakat")

    def test_valid_text_has_no_quality_flags(self):
        self.assertEqual(quality_reasons(good_text()), [])

    def test_short_and_nontext_rows_are_rejected(self):
        self.assertIn("not_text_or_empty", quality_reasons(None))
        self.assertIn("too_short", quality_reasons("Teks singkat saja."))

    def test_url_and_residual_wiki_markup_are_rejected(self):
        text = good_text() + " https://example.org"
        self.assertIn("contains_url", quality_reasons(text))
        self.assertIn("residual_wiki_markup", quality_reasons(good_text() + " {{template}}"))

    def test_email_and_contextual_phone_are_flagged_and_redacted(self):
        email_text = good_text() + " Email admin@example.org untuk informasi."
        self.assertIn("possible_email", quality_reasons(email_text))
        self.assertIn("[EMAIL REDACTED]", redacted_preview(email_text))

        phone_text = good_text() + " Hubungi kami di 0812-3456-7890."
        self.assertIn("possible_phone_with_contact_context", quality_reasons(phone_text))
        self.assertIn("[PHONE REDACTED]", redacted_preview(phone_text))

    def test_phone_without_contact_context_is_not_automatically_flagged(self):
        text = good_text() + " Angka pada dokumen adalah 081234567890."
        self.assertNotIn("possible_phone_with_contact_context", quality_reasons(text))

    def test_commercial_gambling_requires_both_topic_and_cta(self):
        promotional = good_text() + " Slot gacor bonus deposit daftar sekarang."
        educational = good_text() + " Artikel membahas judi online dari sisi sejarah dan hukum."
        self.assertIn("possible_commercial_gambling_promotion", quality_reasons(promotional))
        self.assertNotIn("possible_commercial_gambling_promotion", quality_reasons(educational))

    def test_repeated_words_are_flagged(self):
        self.assertIn("low_word_diversity", quality_reasons(" ".join(["ulang"] * 30)))

    def test_fingerprint_ignores_case_and_punctuation(self):
        self.assertEqual(
            normalized_fingerprint("Halo, Dunia! Ini teks."),
            normalized_fingerprint("HALO dunia ini teks"),
        )

    def test_reservoir_sample_is_deterministic_and_bounded(self):
        rows = [{"n": n} for n in range(100)]
        a = make_reservoir_sample(rows, 10, DEFAULT_SEED)
        b = make_reservoir_sample(rows, 10, DEFAULT_SEED)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 10)
        self.assertEqual(len({row["n"] for row in a}), 10)

    def test_output_validator_requires_pending_human_review(self):
        row = {
            "language": "id",
            "text": good_text(),
            "dataset": "wikimedia/wikipedia",
            "config": "20231101.id",
            "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
            "sample_id": "id-1-abc",
            "human_review_status": "PENDING",
        }
        self.assertEqual(validate_output_records([row]), [])
        row["human_review_status"] = "APPROVED"
        self.assertTrue(validate_output_records([row]))

    def test_gate_fails_for_any_missing_language_or_error(self):
        counts = {lang: 25 for lang in TARGET_LANGUAGES}
        good = evaluate_smoke_gate(
            counts, {}, [], {"wikimedia/wikipedia", "AksaraLLM/aksara-bahasa-daerah-v1"},
            {"wikimedia/wikipedia", "AksaraLLM/aksara-bahasa-daerah-v1"}, 25,
        )
        self.assertTrue(good["smoke_test_passed"])
        self.assertFalse(good["training_approved"])

        missing = dict(counts)
        missing["mad"] = 24
        bad = evaluate_smoke_gate(
            missing, {}, [], {"wikimedia/wikipedia", "AksaraLLM/aksara-bahasa-daerah-v1"},
            {"wikimedia/wikipedia", "AksaraLLM/aksara-bahasa-daerah-v1"}, 25,
        )
        self.assertFalse(bad["smoke_test_passed"])

        source_error = evaluate_smoke_gate(
            counts, {"id": "network error"}, [], {"wikimedia/wikipedia", "AksaraLLM/aksara-bahasa-daerah-v1"},
            {"wikimedia/wikipedia", "AksaraLLM/aksara-bahasa-daerah-v1"}, 25,
        )
        self.assertFalse(source_error["smoke_test_passed"])

    def test_gate_fails_when_any_repository_metadata_is_unverified(self):
        counts = {lang: 25 for lang in TARGET_LANGUAGES}
        result = evaluate_smoke_gate(
            counts, {}, [], {"wikimedia/wikipedia"},
            {"wikimedia/wikipedia", "AksaraLLM/aksara-bahasa-daerah-v1"}, 25,
        )
        self.assertFalse(result["smoke_test_passed"])

    def test_gate_fails_on_output_validation_errors(self):
        counts = {lang: 25 for lang in TARGET_LANGUAGES}
        result = evaluate_smoke_gate(
            counts, {}, [{"record": 1, "error": "bad"}],
            {"wikimedia/wikipedia", "AksaraLLM/aksara-bahasa-daerah-v1"},
            {"wikimedia/wikipedia", "AksaraLLM/aksara-bahasa-daerah-v1"}, 25,
        )
        self.assertFalse(result["smoke_test_passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
