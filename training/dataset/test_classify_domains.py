import unittest
import unittest.mock
import json
import tempfile
from pathlib import Path
from classify_domains import classify, classify_file, is_encyclopedia_reference


class DomainClassificationTests(unittest.TestCase):
    def test_unrealistic_financial_claim_is_classified_as_spam(self):
        self.assertEqual(
            classify("Pasti profit dalam trading dengan rahasia sukses yang dijamin."),
            "financial_spam",
        )

    @unittest.mock.patch("classify_domains.contains_restricted_content", return_value=True)
    def test_shared_policy_signal_is_classified_as_restricted(self, policy):
        self.assertEqual(classify("A neutral sample sentence."), "restricted_content")
        policy.assert_called_once()

    def test_policy_rejected_rows_are_separated_from_candidate_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input.jsonl"
            good = {"text": "Sejarah pendidikan dan budaya masyarakat berkembang dengan beragam tradisi."}
            flagged = {"text": "An ordinary record marked for policy quarantine."}
            source.write_text(
                json.dumps(good, ensure_ascii=False) + "\n" +
                json.dumps(flagged, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            with unittest.mock.patch(
                "classify_domains.contains_restricted_content",
                side_effect=lambda text: "marked for policy quarantine" in text,
            ):
                summary = classify_file(source, root / "out")
            candidates = (root / "out" / "categorized_candidates.jsonl").read_text(encoding="utf-8").splitlines()
            quarantine = (root / "out" / "restricted_topic_quarantine.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(candidates), 1)
            self.assertEqual(len(quarantine), 1)
            self.assertEqual(json.loads(quarantine[0])["domain_status"], "quarantine")
            self.assertFalse(summary["training_approved"])

    def test_biography(self):
        self.assertEqual(classify("Warren Gamaliel Harding adalah seorang politisi Amerika dan Presiden Amerika Serikat yang ke-29."), "encyclopedia_reference")

    def test_news_sports(self):
        self.assertEqual(classify('"Kami kalah karena memang Madura lebih baik dari kami," kata Hartono Ruslan, Jumat malam.'), "news")

    def test_legend_encyclopedia(self):
        self.assertEqual(classify("Ratu Laut Selatan atau Nyi Roro Kidul adalah tokoh legenda yang sangat populer di masyarakat Jawa."), "encyclopedia_reference")

    def test_historical_reference(self):
        self.assertEqual(classify("Perjanjian Salatiga ditandatangani oleh Raden Mas Said pada abad ke-18."), "history_reference")

    def test_bible_excerpt(self):
        self.assertEqual(classify("And the LORD spake unto Moses, saying, and the children of Israel."), "religious_text")

    def test_shakespeare_stage_direction(self):
        self.assertEqual(classify("Enter Clown. O madam, yonders my lord with a patch of velvet."), "literature")

    def test_government_legal(self):
        self.assertEqual(classify("Dengan rahmat Tuhan, Bupati menetapkan peraturan daerah."), "government_legal")

    def test_unclassified_is_not_approved(self):
        self.assertEqual(classify("Teks umum tanpa petunjuk domain khusus."), "general_or_unclassified")

    def test_wikipedia_geography_entry(self):
        text = ("Rotterdam adalah sebuah gemeente Belanda yang terletak di provinsi Holland Selatan. "
                "Sejarah kota ini berawal dari bendungan di Sungai Rotte. Pada tahun 2022 daerah ini "
                "memiliki penduduk sebanyak 655.000 jiwa.")
        self.assertEqual(classify(text), "encyclopedia_reference")

    def test_wikipedia_biography_entry(self):
        text = ("John Dalton adalah seorang ahli kimia dan fisika Inggris. Kehidupan awal John Dalton "
                "dimulai di Cumberland. Dia terkenal karena teori atom.")
        self.assertEqual(classify(text), "encyclopedia_reference")

    def test_reference_entry_with_see_also(self):
        text = "Vught adalah sebuah gemeente Belanda. Lihat pula Daftar munisipalitas Belanda."
        self.assertEqual(classify(text), "encyclopedia_reference")

    def test_antarа_news_not_encyclopedia(self):
        text = "(ANTARA) Delegasi Iran meninggalkan perundingan dengan Amerika Serikat di Swiss pada Minggu."
        self.assertEqual(classify(text), "news")

    def test_commercial_pdf_keyword_page(self):
        text = "Contoh Pengolahan Emas Dan Rencana Bisnis Penambangan PDF contoh bisnis pertambangan batu pdf bar"
        self.assertEqual(classify(text), "general_or_unclassified")

    def test_generic_location_phrase_not_enough(self):
        self.assertFalse(is_encyclopedia_reference("Kapal itu terletak di pelabuhan ketika berita diterbitkan."))


if __name__ == "__main__":
    unittest.main()
