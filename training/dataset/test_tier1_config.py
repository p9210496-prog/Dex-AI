import json
import unittest
from pathlib import Path


CONFIG = Path(__file__).with_name("sources.tier1.json")


class Tier1ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(CONFIG.read_text(encoding="utf-8"))

    def test_only_user_listed_sources_are_active(self):
        active = {item["dataset"] for item in self.data["active_sources"]}
        self.assertEqual(active, {
            "HuggingFaceFW/finewiki",
            "wikimedia/wikisource",
            "common-pile/wikimedia_filtered",
            "PleIAs/common_corpus",
            "CohereLabs/aya_dataset",
            "OpenAssistant/oasst2",
            "databricks/databricks-dolly-15k",
        })

    def test_finewiki_and_wikisource_have_id_and_en_configs(self):
        sources = {(x["dataset"], x.get("config")) for x in self.data["active_sources"]}
        self.assertIn(("HuggingFaceFW/finewiki", "id"), sources)
        self.assertIn(("HuggingFaceFW/finewiki", "en"), sources)
        self.assertIn(("wikimedia/wikisource", "20231201.id"), sources)
        self.assertIn(("wikimedia/wikisource", "20231201.en"), sources)

    def test_item_metadata_mappings_are_preserved(self):
        items = {x["source_id"]: x for x in self.data["active_sources"]}
        self.assertEqual(items["wikimedia_filtered_id_en"]["license_path"], "metadata.license")
        self.assertEqual(items["wikimedia_filtered_id_en"]["source_url_path"], "metadata.url")
        self.assertEqual(items["wikimedia_filtered_id_en"]["filter_path"], "metadata.namespace")
        self.assertEqual(items["wikimedia_filtered_id_en"]["allowed_values"], ["0"])
        self.assertEqual(items["dolly_chat_en"]["filter_path"], "context")
        self.assertEqual(items["dolly_chat_en"]["allowed_values"], [""])
        self.assertEqual(items["common_corpus_id_en"]["license_column"], "license")
        self.assertEqual(items["common_corpus_id_en"]["source_url_column"], "identifier")

    def test_chat_schemas_match_verified_cards(self):
        items = {x["source_id"]: x for x in self.data["active_sources"]}
        aya = items["aya_chat_id_en"]
        self.assertEqual((aya["input_column"], aya["output_column"], aya["language_column"]),
                         ("inputs", "targets", "language_code"))
        oasst = items["oasst2_chat_id_en"]
        self.assertEqual((oasst["text_column"], oasst["role_column"], oasst["language_column"]),
                         ("text", "role", "lang"))
        self.assertEqual((oasst["parent_id_column"], oasst["message_id_column"]),
                         ("parent_id", "message_id"))
        dolly = items["dolly_chat_en"]
        self.assertEqual((dolly["input_column"], dolly["context_column"], dolly["output_column"]),
                         ("instruction", "context", "response"))

    def test_unverified_sources_are_deferred_not_silently_replaced(self):
        deferred = {x["source_id"]: x for x in self.data["deferred_sources"]}
        self.assertIn("wikibooks_id", deferred)
        self.assertIn("common_pile_comma_en", deferred)
        self.assertIn("wikimedia_dumps_id", deferred)
        self.assertFalse(self.data["training_approved"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
