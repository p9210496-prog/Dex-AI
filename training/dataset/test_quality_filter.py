import unittest
from quality_filter import inspect_row


class QualityFilterTests(unittest.TestCase):
    def test_promotional_gambling_is_quarantined(self):
        text = ("Situs slot gacor terbaik, daftar sekarang dan klaim bonus deposit. " * 5)
        _, reasons = inspect_row({"text": text})
        self.assertIn("likely_gambling_promotion", reasons)

    def test_educational_gambling_discussion_is_not_promotion(self):
        text = ("Penelitian ini membahas sejarah perjudian dan dampaknya terhadap masyarakat. " * 4)
        _, reasons = inspect_row({"text": text})
        self.assertNotIn("likely_gambling_promotion", reasons)

    def test_contact_details_are_flagged(self):
        text = ("Informasi ini menjelaskan kebijakan layanan secara lengkap. " * 4) + " Hubungi admin@example.com."
        _, reasons = inspect_row({"text": text})
        self.assertIn("possible_personal_contact", reasons)

    def test_short_text_is_flagged(self):
        _, reasons = inspect_row({"text": "Teks pendek."})
        self.assertIn("too_short_chars", reasons)


if __name__ == "__main__":
    unittest.main()
