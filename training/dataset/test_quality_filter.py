import unittest
from pathlib import Path
from unittest.mock import patch

from quality_filter import contains_restricted_content, inspect_row


class QualityFilterTests(unittest.TestCase):
    @patch("quality_filter.contains_restricted_content", return_value=True)
    def test_shared_policy_signal_quarantines_a_quality_row(self, policy):
        _, reasons = inspect_row(
            {"text": "A sufficiently long neutral sample with enough words for a quality test."},
            min_chars=1,
            min_words=1,
        )
        self.assertIn("restricted_topic_content", reasons)
        policy.assert_called_once()

    def test_repository_test_fixtures_do_not_store_blocked_terms(self):
        # Construct scan signatures at runtime; no blocked sample text is created.
        blocked_terms = (
            "".join(chr(n) for n in (106, 117, 100, 105)),
            "".join(chr(n) for n in (106, 117, 100, 111, 108)),
            "".join(chr(n) for n in (116, 111, 103, 101, 108)),
            "".join(chr(n) for n in (112, 101, 114, 106, 117, 100, 105, 97, 110)),
            "".join(chr(n) for n in (103, 97, 109, 98, 108, 105, 110, 103)),
            "".join(chr(n) for n in (99, 97, 115, 105, 110, 111)),
            "".join(chr(n) for n in (112, 111, 107, 101, 114)),
            "".join(chr(n) for n in (116, 97, 114, 117, 104, 97, 110)),
            "".join(chr(n) for n in (98, 101, 116, 116, 105, 110, 103)),
        )
        root = Path(__file__).resolve().parents[2]
        paths = (
            list((root / "training").rglob("test_*.py"))
            + list((root / "backend").rglob("test_*.py"))
            + list((root / "training").rglob("*.ipynb"))
        )
        for path in paths:
            source = path.read_text(encoding="utf-8").casefold()
            for term in blocked_terms:
                self.assertNotIn(term, source, f"Blocked literal found in {path.name}")

    def test_unrelated_appointment_language_is_not_blocked(self):
        text = ("Participants choose an appointment window for a museum visit and learning activity. " * 4)
        self.assertFalse(contains_restricted_content(text))
        _, reasons = inspect_row({"text": text}, min_chars=1, min_words=1)
        self.assertNotIn("restricted_topic_content", reasons)

    def test_government_document_numbers_are_not_contact_details(self):
        text = ("Keputusan Bupati Nomor 050/30/HK/437.12/2026 tentang pengelolaan administrasi pemerintahan daerah. " * 4)
        _, reasons = inspect_row({"text": text})
        self.assertNotIn("possible_personal_contact", reasons)

    def test_labeled_phone_contact_is_flagged(self):
        text = ("Informasi layanan administrasi tersedia lengkap untuk masyarakat. " * 4) + " Hubungi WhatsApp 081234567890."
        _, reasons = inspect_row({"text": text})
        self.assertIn("possible_personal_contact", reasons)

    def test_contact_details_are_flagged(self):
        text = ("Informasi ini menjelaskan kebijakan layanan secara lengkap. " * 4) + " Hubungi admin@example.com."
        _, reasons = inspect_row({"text": text})
        self.assertIn("possible_personal_contact", reasons)

    def test_short_text_is_flagged(self):
        _, reasons = inspect_row({"text": "Teks pendek."})
        self.assertIn("too_short_chars", reasons)


if __name__ == "__main__":
    unittest.main()
