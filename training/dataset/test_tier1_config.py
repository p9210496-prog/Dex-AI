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
            "common-pile/wikimedia_filtered",
            "PleIAs/common_corpus",
            "CohereLabs/aya_dataset",
            "CohereLabs/aya_collection_language_split",
            "OpenAssistant/oasst2",
            "databricks/databricks-dolly-15k",
        })

    def test_aya_collection_configs_are_commercial_candidate_splits(self):
        items = {x["source_id"]: x for x in self.data["active_sources"]}
        ind = items["aya_collection_ind"]
        en = items["aya_collection_en"]
        self.assertEqual((ind["config"], ind["language_column"], ind["language_values"]),
                         ("indonesian", "language", {"id": ["ind"]}))
        self.assertEqual((en["config"], en["language_column"], en["language_values"]),
                         ("english", "language", {"en": ["eng"]}))
        for item in (ind, en):
            self.assertEqual(item["licenses"], ["Apache 2.0"])
            self.assertEqual(item["task"], "chat_qa")
            self.assertEqual((item["input_column"], item["output_column"]), ("inputs", "targets"))

    def test_finewiki_id_and_en_configs_are_active(self):
        sources = {(x["dataset"], x.get("config")) for x in self.data["active_sources"]}
        self.assertIn(("HuggingFaceFW/finewiki", "id"), sources)
        self.assertIn(("HuggingFaceFW/finewiki", "en"), sources)

    def test_wikisource_is_held_for_work_level_rights_review(self):
        deferred = {x["source_id"]: x for x in self.data["deferred_sources"]}
        self.assertEqual(deferred["wikisource_id"]["status"], "hold_missing_work_level_rights")
        self.assertEqual(deferred["wikisource_en"]["status"], "hold_missing_work_level_rights")
        self.assertNotIn("wikimedia/wikisource",
                         {x["dataset"] for x in self.data["active_sources"]})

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
