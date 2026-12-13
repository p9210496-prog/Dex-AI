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

    def test_neutral_encyclopedia_prose_is_not_gambling_promotion(self):
        text = ("Sejarah kota ini membahas casino, taruhan masyarakat, dan situs resmi pemerintah. " * 4)
        _, reasons = inspect_row({"text": text})
        self.assertNotIn("likely_gambling_promotion", reasons)

    def test_travel_slot_availability_is_not_gambling(self):
        text = ("Slot tersedia untuk paket wisata Raja Ampat, hubungi tim perjalanan untuk informasi lengkap. " * 4)
        _, reasons = inspect_row({"text": text})
        self.assertNotIn("likely_gambling_promotion", reasons)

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
