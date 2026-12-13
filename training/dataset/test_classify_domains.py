import unittest
from classify_domains import classify


class DomainClassificationTests(unittest.TestCase):
    def test_iq_option_promotional_spam(self):
        text = ("Trik jitu strategi sukses trading IQ Option detik pasti profit "
                "rahasia sukses trading Forex. ")
        self.assertEqual(classify(text), "financial_spam")

    def test_gambling_promotion(self):
        self.assertEqual(classify("Situs slot gacor dan judi online daftar sekarang."), "gambling_spam")

    def test_biography(self):
        text = ("Warren Gamaliel Harding adalah seorang politisi Amerika dan "
                "Presiden Amerika Serikat yang ke-29.")
        self.assertEqual(classify(text), "encyclopedia")

    def test_news_sports(self):
        text = ('"Kami kalah karena memang Madura lebih baik dari kami," kata Hartono Ruslan, Jumat malam.')
        self.assertEqual(classify(text), "news")

    def test_legend_encyclopedia(self):
        text = ("Ratu Laut Selatan atau Nyi Roro Kidul adalah tokoh legenda yang "
                "sangat populer di masyarakat Jawa.")
        self.assertEqual(classify(text), "encyclopedia")

    def test_historical_reference(self):
        text = ("Perjanjian Salatiga ditandatangani oleh Raden Mas Said pada abad ke-18.")
        self.assertEqual(classify(text), "history_reference")

    def test_bible_excerpt(self):
        text = ("And the LORD spake unto Moses, saying, and the children of Israel.")
        self.assertEqual(classify(text), "religious_text")

    def test_shakespeare_stage_direction(self):
        text = ("Enter Clown. O madam, yonders my lord with a patch of velvet.")
        self.assertEqual(classify(text), "literature")

    def test_government_legal(self):
        text = ("Dengan rahmat Tuhan, Bupati menetapkan peraturan daerah.")
        self.assertEqual(classify(text), "government_legal")

    def test_unclassified_is_not_approved(self):
        self.assertEqual(classify("Teks umum tanpa petunjuk domain khusus."), "general_or_unclassified")


if __name__ == "__main__":
    unittest.main()
