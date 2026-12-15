import unittest
from classify_domains import classify, is_encyclopedia_reference


class DomainClassificationTests(unittest.TestCase):
    def test_iq_option_promotional_spam(self):
        self.assertEqual(classify("Trik jitu strategi sukses trading IQ Option detik pasti profit rahasia sukses trading Forex."), "financial_spam")

    def test_blocked_topic_is_classified_as_restricted(self):
        blocked = "".join(chr(n) for n in (106, 117, 100, 105))
        self.assertEqual(classify("Materi bertopik " + blocked + "."), "restricted_content")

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
