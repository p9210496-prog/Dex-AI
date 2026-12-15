import unittest
from quality_filter import contains_restricted_content, inspect_row


def _blocked_fixture():
    # Build the excluded marker from code points rather than storing the term.
    word = "".join(chr(n) for n in (116, 111, 103, 101, 108))
    return ("Materi ini memuat topik yang tidak boleh masuk korpus: " + word + ". ") * 5


class QualityFilterTests(unittest.TestCase):
    def test_blocked_topic_is_quarantined_without_any_promotion_signal(self):
        _, reasons = inspect_row({"text": _blocked_fixture()})
        self.assertIn("restricted_topic_content", reasons)

    def test_spacing_and_zero_width_obfuscation_are_still_blocked(self):
        obfuscated = "t\u200bo\u200bg\u200be\u200bl"
        self.assertTrue(contains_restricted_content(obfuscated))

    def test_unrelated_use_of_slot_is_not_blocked(self):
        text = ("Peserta memilih slot waktu untuk kunjungan museum dan kegiatan belajar. " * 4)
        self.assertFalse(contains_restricted_content(text))
        _, reasons = inspect_row({"text": text})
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
