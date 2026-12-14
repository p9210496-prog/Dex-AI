import unittest
from tier1_import import (
    build_pretrain_record, get_path, language_from_row, normalize_text,
    _fingerprint, _is_gambling_promo
)


class FakeScore:
    def __init__(self, name, value):
        self.language = type("Lang", (), {"name": name})()
        self.value = value


class FakeDetector:
    def __init__(self, name="INDONESIAN", value=0.99):
        self.name, self.value = name, value

    def compute_language_confidence_values(self, text):
        return [FakeScore(self.name, self.value)] if text else []


class Tier1ImportTests(unittest.TestCase):
    def test_nested_path_and_normalization(self):
        self.assertEqual(get_path({"a":{"b":"x"}}, "a.b"), "x")
        self.assertEqual(normalize_text("  Halo\n dunia <br> "), "Halo dunia")

    def test_language_metadata_maps_to_id_en(self):
        source = {"language_column":"language","language_values":{"id":["Indonesian"],"en":["English"]}}
        self.assertEqual(language_from_row({"language":"Indonesian"},source,None),("id","metadata"))
        self.assertEqual(language_from_row({"language":"English"},source,None),("en","metadata"))

    def test_detector_separates_indonesian_and_english(self):
        source = {"language_strategy":"detect_id_en","text_column":"text"}
        self.assertEqual(language_from_row({"text":"Ini adalah contoh kalimat bahasa Indonesia."},source,FakeDetector()),("id","lingua"))
        self.assertEqual(language_from_row({"text":"This is an English sentence."},source,FakeDetector("ENGLISH")),("en","lingua"))

    def test_wikimedia_nested_item_license_and_url(self):
        source = {
            "source_id":"wikimedia_filtered_id_en",
            "dataset":"common-pile/wikimedia_filtered",
            "task":"pretrain","language_strategy":"detect_id_en",
            "text_column":"text","license_path":"metadata.license",
            "source_url_path":"metadata.url","rights_basis":"item_metadata"
        }
        row = {
            "id":"1","text":"Ini merupakan contoh kalimat bahasa Indonesia yang cukup panjang untuk diuji.",
            "metadata":{"license":"Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/","url":"https://id.wikibooks.org/wiki/Test"}
        }
        rec, reasons, lang = build_pretrain_record(row,source,FakeDetector())
        self.assertEqual(lang,"id")
        self.assertEqual(rec["source_url"],"https://id.wikibooks.org/wiki/Test")
        self.assertEqual(rec["rights_category"],"cc_by_sa")
        self.assertEqual(reasons,[])

    def test_gambling_requires_promotional_cta(self):
        self.assertTrue(_is_gambling_promo("Slot gacor daftar sekarang dan deposit bonus"))
        self.assertFalse(_is_gambling_promo("Artikel ini membahas sejarah judi online."))

    def test_fingerprint_is_deterministic(self):
        self.assertEqual(_fingerprint("Halo dunia"),_fingerprint("halo   dunia"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
