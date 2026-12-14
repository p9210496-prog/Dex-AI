import unittest
from license_filter import canonicalize_license, classify_row


class LicenseFilterTests(unittest.TestCase):
    def test_public_domain_and_cc0_are_recognized(self):
        self.assertEqual(canonicalize_license("Public Domain"), "public_domain")
        self.assertEqual(canonicalize_license("CC0 1.0"), "cc0")

    def test_attribution_and_sharealike_are_separate(self):
        self.assertEqual(canonicalize_license("CC BY 4.0"), "cc_by")
        self.assertEqual(canonicalize_license("CC BY-SA 4.0"), "cc_by_sa")
        self.assertEqual(canonicalize_license("GFDL"), "cc_by_sa")

    def test_unknown_and_composite_licenses_fail_closed(self):
        self.assertIsNone(canonicalize_license(None))
        self.assertIsNone(canonicalize_license("CC0 / CC BY / MIT"))

    def test_pd_cc0_policy_accepts_only_pd_or_cc0_with_source_url(self):
        row = {"dataset":"PleIAs/common_corpus","license":"CC0 1.0","source_url":"https://example.org/a"}
        self.assertEqual(classify_row(row, "pd_cc0"), ("cc0", []))
        row["license"] = "CC BY 4.0"
        self.assertIn("license_not_allowed_by_policy", classify_row(row, "pd_cc0")[1])

    def test_missing_url_is_quarantined(self):
        row = {"dataset":"PleIAs/common_corpus","license":"Public Domain"}
        self.assertIn("missing_source_url", classify_row(row, "pd_cc0")[1])

    def test_web_crawl_is_quarantined_even_if_packaging_is_cc_by(self):
        row = {"dataset":"oscar-corpus/mOSCAR","license":"CC BY 4.0","source_url":"https://example.org/a"}
        self.assertIn("web_crawl_underlying_rights_not_verified", classify_row(row, "attribution")[1])

    def test_sharealike_is_not_allowed_in_attribution_only_policy(self):
        row = {"dataset":"FineWiki","license":"CC BY-SA 4.0","source_url":"https://example.org/a"}
        self.assertIn("license_not_allowed_by_policy", classify_row(row, "attribution")[1])

    def test_mit_is_allowed_in_attribution_policy(self):
        row = {"dataset":"PleIAs/common_corpus","license":"MIT","source_url":"https://example.org/a"}
        self.assertEqual(classify_row(row, "attribution"), ("mit", []))


if __name__ == "__main__":
    unittest.main(verbosity=2)
