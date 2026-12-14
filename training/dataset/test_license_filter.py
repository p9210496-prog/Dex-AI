import unittest
from license_filter import canonicalize_license, classify_row


class LicenseFilterTests(unittest.TestCase):
    def row(self, **overrides):
        value = {
            "dataset_source": "PleIAs/common_corpus",
            "license": "CC0 1.0",
            "source_url": "https://example.org/doc/1",
            "rights_basis": "item_metadata",
        }
        value.update(overrides)
        return value

    def test_exact_license_ids_are_recognized(self):
        self.assertEqual(canonicalize_license("Public Domain"), "public_domain")
        self.assertEqual(canonicalize_license("CC0 1.0 Universal"), "cc0")
        self.assertEqual(canonicalize_license("CC BY 4.0"), "cc_by")
        self.assertEqual(canonicalize_license("CC BY-SA 4.0"), "cc_by_sa")
        self.assertEqual(canonicalize_license("GFDL"), "gfdl")
        self.assertEqual(canonicalize_license("Apache 2.0"), "apache_2_0")

    def test_no_substring_false_positives(self):
        self.assertIsNone(canonicalize_license("limited permission"))
        self.assertIsNone(canonicalize_license("mitochondrial research"))
        self.assertIsNone(canonicalize_license("ODC-PDDL"))
        self.assertIsNone(canonicalize_license("CC0 / CC BY / MIT"))

    def test_nested_wikimedia_item_metadata_is_read(self):
        row = self.row(
            dataset_source="common-pile/wikimedia_filtered",
            license=None,
            metadata={
                "license": "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/",
                "url": "https://id.wikibooks.org/wiki/Example",
            },
            source_url=None,
            rights_basis="item_metadata",
        )
        self.assertEqual(classify_row(row, "sharealike"), ("cc_by_sa", []))

    def test_identifier_can_preserve_document_origin(self):
        row = self.row(source_url=None, identifier="https://example.org/original")
        self.assertEqual(classify_row(row, "pd_cc0"), ("cc0", []))

    def test_dataset_card_basis_requires_explicit_license_and_source(self):
        row = self.row(
            dataset_source="HuggingFaceFW/finewiki",
            license=None,
            licenses=["CC BY-SA 4.0", "GFDL"],
            source_url="https://en.wikipedia.org/wiki/Example",
            rights_basis="dataset_card",
        )
        self.assertEqual(classify_row(row, "sharealike"), ("cc_by_sa", []))

    def test_policy_controls_sharealike(self):
        row = self.row(license="CC BY-SA 4.0")
        self.assertIn("license_not_allowed_by_policy", classify_row(row, "attribution")[1])
        self.assertEqual(classify_row(row, "sharealike"), ("cc_by_sa", []))

    def test_web_crawl_requires_item_level_rights(self):
        row = self.row(
            dataset_source="HuggingFaceFW/fineweb-2",
            rights_basis="dataset_card",
            license="ODC-BY 1.0",
        )
        self.assertIn("web_crawl_requires_item_level_rights", classify_row(row, "sharealike")[1])
        row["rights_basis"] = "item_metadata"
        self.assertEqual(classify_row(
            {**row, "license": "CC0 1.0"}, "sharealike"
        ), ("cc0", []))
        self.assertIn("missing_or_ambiguous_license", classify_row(
            {**row, "license": None}, "sharealike"
        )[1])

    def test_missing_rights_basis_and_url_fail_closed(self):
        row = self.row(rights_basis=None, source_url=None)
        reasons = classify_row(row, "pd_cc0")[1]
        self.assertIn("missing_or_unverified_rights_basis", reasons)
        self.assertIn("missing_source_url", reasons)

    def test_dataset_level_license_is_not_implicitly_assumed(self):
        row = self.row(license=None, licenses=None, rights_basis="dataset_card")
        self.assertIn("missing_or_ambiguous_license", classify_row(row, "sharealike")[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
