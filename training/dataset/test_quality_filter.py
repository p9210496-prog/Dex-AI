import unittest
from pathlib import Path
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
        punctuated = ".".join(chr(n) for n in (106, 117, 100, 105))
        self.assertTrue(contains_restricted_content(punctuated))

    def test_repository_test_fixtures_do_not_store_blocked_terms(self):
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
