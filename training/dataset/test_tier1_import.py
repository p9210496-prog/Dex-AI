import unittest
from tier1_import import (
    build_pretrain_record, build_oasst_context, get_path, language_from_row,
    normalize_text, _fingerprint, _is_gambling_promo, _verify_text_language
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


    def test_oasst_context_reconstructs_multiturn_parent_chain(self):
        messages = {
            "u1": {"message_id":"u1","parent_id":None,"role":"prompter","lang":"en","text":"Hello"},
            "a1": {"message_id":"a1","parent_id":"u1","role":"assistant","lang":"en","text":"Hi there"},
            "u2": {"message_id":"u2","parent_id":"a1","role":"prompter","lang":"en","text":"How are you?"},
        }
        self.assertEqual(
            build_oasst_context(messages,"u2","en"),
            "User: Hello\\nAssistant: Hi there\\nUser: How are you?"
        )

    def test_oasst_context_rejects_cross_language_ancestry(self):
        messages = {
            "u1": {"message_id":"u1","parent_id":None,"role":"prompter","lang":"id","text":"Halo"},
            "a1": {"message_id":"a1","parent_id":"u1","role":"assistant","lang":"id","text":"Hai"},
        }
        self.assertEqual(build_oasst_context(messages,"a1","en"),"")

    def test_metadata_language_verification_uses_text(self):
        ok, reason = _verify_text_language(
            "Ini adalah kalimat bahasa Indonesia yang cukup panjang untuk diverifikasi.",
            "id", FakeDetector("INDONESIAN", 0.99)
        )
        self.assertTrue(ok)
        self.assertEqual(reason,"metadata_plus_lingua")
        ok, reason = _verify_text_language(
            "This is an English sentence used for a test.",
            "id", FakeDetector("ENGLISH", 0.99)
        )
        self.assertFalse(ok)
        self.assertEqual(reason,"language_mismatch")

    def test_fingerprint_is_deterministic(self):
        self.assertEqual(_fingerprint("Halo dunia"),_fingerprint("halo   dunia"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
