import json
from datetime import datetime
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from quality_filter import contains_restricted_content, inspect_row
from tier1_import import (
    build_pretrain_record, build_oasst_context, get_path, language_from_row,
    normalize_text, _fingerprint, _verify_text_language, matches_source_filters,
    source_target_languages, language_quota_met, _source_metadata, _json_safe, run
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

    def test_importer_quarantines_rows_rejected_by_shared_content_policy(self):
        source = {
            "source_id": "policy-test",
            "dataset": "test/qa",
            "task": "chat_qa",
            "language_column": "lang",
            "language_values": {"en": ["en"]},
            "input_column": "prompt",
            "output_column": "answer",
            "rights_basis": "dataset_card",
            "licenses": ["Apache 2.0"],
            "source_url": "https://example.org/policy-test",
        }
        row = {
            "lang": "en",
            "prompt": "Please explain this ordinary subject in detail.",
            "answer": (
                "This is a sufficiently long English response with distinct words "
                "and a complete explanation for a policy-routing test."
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "active_sources": [source], "deferred_sources": [], "training_approved": False
            }), encoding="utf-8")
            with (
                patch("tier1_import._load_stream", return_value=(iter([row]), "test-revision")),
                patch("tier1_import._make_detector", return_value=None),
                patch("tier1_import.contains_restricted_content", return_value=True),
            ):
                report = run(
                    config_path, root / "out", limit_per_source=1,
                    max_scan_per_source=10, min_chars=1, min_words=1
                )
            self.assertEqual(report["candidate_rows_by_source"].get("policy-test", 0), 0)
            self.assertEqual(report["quarantined_by_reason"]["restricted_topic_content"], 1)
            self.assertFalse(report["training_approved"])


    def test_oasst_context_reconstructs_multiturn_parent_chain(self):
        messages = {
            "u1": {"message_id":"u1","parent_id":None,"role":"prompter","lang":"en","text":"Hello"},
            "a1": {"message_id":"a1","parent_id":"u1","role":"assistant","lang":"en","text":"Hi there"},
            "u2": {"message_id":"u2","parent_id":"a1","role":"prompter","lang":"en","text":"How are you?"},
        }
        self.assertEqual(
            build_oasst_context(messages,"u2","en"),
            "User: Hello\nAssistant: Hi there\nUser: How are you?"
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

    def test_source_language_targets_follow_config(self):
        self.assertEqual(source_target_languages({"language":"id"}),("id",))
        self.assertEqual(
            source_target_languages({"language_values":{"en":["eng"],"id":["ind"]}}),
            ("en","id"),
        )
        self.assertEqual(
            source_target_languages({"language_strategy":"detect_id_en"}),
            ("id","en"),
        )
        self.assertTrue(language_quota_met({"id":2,"en":2},("id","en"),2))
        self.assertFalse(language_quota_met({"id":2,"en":1},("id","en"),2))

    def test_mixed_chat_qa_sampling_fills_each_language_quota(self):
        source = {
            "source_id":"mixed-qa","dataset":"test/mixed-qa","task":"chat_qa",
            "language_column":"lang","language_values":{"id":["id"],"en":["en"]},
            "input_column":"prompt","output_column":"answer",
            "rights_basis":"dataset_card","licenses":["Apache 2.0"],
            "source_url":"https://example.org/mixed-qa"
        }
        def row(lang, n):
            label = "English" if lang == "en" else "Bahasa Indonesia"
            prompt = f"Explain subject {n} in a careful and detailed way"
            answer = (
                f"This is a sufficiently long {label} response number {n} "
                "with distinct words and a complete explanation for testing."
            )
            return {"lang":lang,"prompt":prompt,"answer":answer}
        rows = [row("en",1),row("en",2),row("en",3),row("id",1),row("id",2)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "active_sources":[source],"deferred_sources":[],"training_approved":False
            }),encoding="utf-8")
            with patch("tier1_import._load_stream", return_value=(iter(rows),"test-revision")), \
                 patch("tier1_import._make_detector", return_value=None):
                report = run(
                    config_path,root/"out",limit_per_source=1,
                    max_scan_per_source=20,min_chars=1,min_words=1
                )
            self.assertEqual(report["candidate_rows_by_language"],{"en":1,"id":1})
            self.assertEqual(report["source_reports"][0]["accepted_candidates_by_language"],{"en":1,"id":1})
            self.assertTrue(report["source_reports"][0]["quota_met"])
            self.assertEqual(report["source_reports"][0]["scanned"],4)

    def test_mixed_chat_tree_sampling_fills_each_language_quota(self):
        source = {
            "source_id":"mixed-tree","dataset":"test/mixed-tree","task":"chat_tree",
            "language_column":"lang","text_column":"text","role_column":"role",
            "parent_id_column":"parent_id","message_id_column":"message_id",
            "deleted_column":"deleted","rights_basis":"dataset_card",
            "licenses":["Apache 2.0"],"source_url":"https://example.org/mixed-tree",
            "language_values":{"id":["id"],"en":["en"]}
        }
        rows = [
            {"message_id":"eu1","parent_id":None,"role":"prompter","lang":"en","text":"Please explain this topic","deleted":False},
            {"message_id":"ea1","parent_id":"eu1","role":"assistant","lang":"en","text":"Here is a sufficiently detailed English answer with several distinct words.","deleted":False},
            {"message_id":"iu1","parent_id":None,"role":"prompter","lang":"id","text":"Tolong jelaskan topik ini","deleted":False},
            {"message_id":"ia1","parent_id":"iu1","role":"assistant","lang":"id","text":"Berikut penjelasan bahasa Indonesia yang cukup rinci dengan beberapa kata berbeda.","deleted":False}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "active_sources":[source],"deferred_sources":[],"training_approved":False
            }),encoding="utf-8")
            with patch("tier1_import._load_stream", return_value=(iter(rows),"test-revision")), \
                 patch("tier1_import._make_detector", return_value=None):
                report = run(
                    config_path,root/"out",limit_per_source=1,
                    max_scan_per_source=20,min_chars=1,min_words=1
                )
            self.assertEqual(report["candidate_rows_by_language"],{"en":1,"id":1})
            self.assertTrue(report["source_reports"][0]["quota_met"])
            self.assertEqual(report["source_reports"][0]["scanned"],4)


    def test_quality_gate_accepts_plain_text_and_mapping(self):
        text = "This is a sufficiently long example sentence with many words to test the quality filter safely."
        _, str_reasons = inspect_row(text, min_chars=1, min_words=1)
        _, dict_reasons = inspect_row({"text": text}, min_chars=1, min_words=1)
        self.assertEqual(str_reasons, [])
        self.assertEqual(dict_reasons, [])
        _, invalid_reasons = inspect_row(12345, min_chars=1, min_words=1)
        self.assertIn("invalid_row_shape", invalid_reasons)

    def test_bounded_import_integration_for_all_supported_task_types(self):
        long_text = (
            "This is a sufficiently detailed sample passage with enough distinct words "
            "to pass the lightweight test quality gate without including URLs or contacts."
        )
        sources = [
            {
                "source_id":"pre","dataset":"test/pre","task":"pretrain","language":"en",
                "text_column":"text","source_url_column":"url","rights_basis":"dataset_card",
                "licenses":["CC BY 4.0"],"source_url":"https://example.org/pre"
            },
            {
                "source_id":"qa","dataset":"test/qa","task":"chat_qa","language_column":"language_code",
                "language_values":{"id":["ind"],"en":["eng"]},"input_column":"inputs",
                "output_column":"targets","rights_basis":"dataset_card","licenses":["Apache 2.0"],
                "source_url":"https://example.org/qa"
            },
            {
                "source_id":"instruction","dataset":"test/instruction","task":"chat_instruction",
                "language":"en","input_column":"instruction","context_column":"context",
                "output_column":"response","rights_basis":"dataset_card","licenses":["CC BY-SA 3.0"],
                "source_url":"https://example.org/instruction",
                "filter_path":"context","allowed_values":[""],
                "filter_reason":"dolly_context_requires_source_attribution"
            },
            {
                "source_id":"tree","dataset":"test/tree","task":"chat_tree",
                "language_column":"lang","text_column":"text","role_column":"role",
                "parent_id_column":"parent_id","message_id_column":"message_id",
                "deleted_column":"deleted","rights_basis":"dataset_card","licenses":["Apache 2.0"],
                "source_url":"https://example.org/tree"
            }
        ]
        data = {
            "test/pre":[{"text":long_text,"url":"https://example.org/pre/1"}],
            "test/qa":[{"language_code":"eng","inputs":"Explain this topic in detail",
                        "targets":long_text}],
            "test/instruction":[
                {"instruction":"Explain a topic","context":"unattributed copied passage",
                 "response":"This is a separate, clear and helpful answer."},
                {"instruction":"Explain a different topic","context":"",
                 "response":"This is another separate, clear and helpful answer."}
            ],
            "test/tree":[
                {"message_id":"u1","parent_id":None,"role":"prompter","lang":"en",
                 "text":"Please explain this subject","deleted":False},
                {"message_id":"a1","parent_id":"u1","role":"assistant","lang":"en",
                 "text":"Here is a detailed explanation with enough context and distinct words.",
                 "deleted":False}
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "active_sources":sources,
                "deferred_sources":[],
                "training_approved":False
            }),encoding="utf-8")
            def fake_load(source):
                return iter(data[source["dataset"]]), "test-revision-123"
            with patch("tier1_import._load_stream", side_effect=fake_load), \
                 patch("tier1_import._make_detector", return_value=None):
                report = run(config_path, root / "out", limit_per_source=1,
                             max_scan_per_source=20, min_chars=1, min_words=1)
            self.assertEqual(len(report["source_reports"]),4)
            self.assertTrue(all(x["status"]=="completed" for x in report["source_reports"]))
            self.assertEqual(report["candidate_rows_by_source"],
                             {"pre":1,"qa":1,"instruction":1,"tree":1})
            instruction_report = next(x for x in report["source_reports"] if x["source_id"]=="instruction")
            self.assertEqual(instruction_report["quarantined_by_reason"],
                             {"dolly_context_requires_source_attribution":1})
            self.assertEqual(instruction_report["scanned"],2)
            self.assertFalse(report["training_approved"])
            pre_lines=(root/"out"/"pretrain_tier1_candidates.jsonl").read_text().splitlines()
            chat_lines=(root/"out"/"chat_tier1_candidates.jsonl").read_text().splitlines()
            self.assertEqual(len(pre_lines),1)
            self.assertEqual(len(chat_lines),3)
            pre_record = json.loads(pre_lines[0])
            self.assertEqual(pre_record["rights_review_status"], "pending")
            self.assertTrue(pre_record["manual_rights_review_required"])
            chat_record = json.loads(chat_lines[0])
            self.assertEqual(chat_record["rights_review_status"], "pending")
            self.assertTrue(chat_record["manual_rights_review_required"])
            tree_record=[json.loads(x) for x in chat_lines if json.loads(x)["source_id"]=="tree"][0]
            self.assertIn("Please explain this subject",tree_record["instruction"])
            self.assertIn("Here is a detailed explanation",tree_record["output"])


    def test_non_mapping_stream_rows_are_quarantined_not_crashed(self):
        source = {
            "source_id":"bad-row","dataset":"test/bad-row","task":"pretrain",
            "language":"en","text_column":"text","source_url_column":"url",
            "rights_basis":"dataset_card","licenses":["CC BY 4.0"],
            "source_url":"https://example.org/bad-row"
        }
        valid_text = (
            "This is a sufficiently detailed sample passage with enough distinct words "
            "to pass the lightweight test quality gate without including URLs or contacts."
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "active_sources":[source],"deferred_sources":[],"training_approved":False
            }), encoding="utf-8")
            def fake_load(_source):
                return iter(["unexpected string row", ["unexpected", "list row"], {"text":valid_text,"url":"https://example.org/1"}]), "test-revision"
            with patch("tier1_import._load_stream", side_effect=fake_load), \
                 patch("tier1_import._make_detector", return_value=None):
                report = run(config_path, root / "out", limit_per_source=1,
                             max_scan_per_source=10, min_chars=1, min_words=1)
            self.assertEqual(report["source_reports"][0]["status"], "completed")
            self.assertEqual(report["source_reports"][0]["quarantined_by_reason"],
                             {"row_not_mapping":2})
            quarantine = (root/"out"/"tier1_quarantine.jsonl").read_text(encoding="utf-8")
            self.assertIn("unexpected string row", quarantine)
            quarantine_rows = [json.loads(line) for line in quarantine.splitlines() if line.strip()]
            self.assertEqual(len(quarantine_rows), 2)
            self.assertEqual(
                [row["record_shape"] for row in quarantine_rows],
                ["str", "list"],
            )
            candidates = (root/"out"/"pretrain_tier1_candidates.jsonl").read_text(encoding="utf-8")
            self.assertEqual(len(candidates.splitlines()), 1)

    def test_wikimedia_source_filter_keeps_only_main_namespace(self):
        source = {"filter_path":"metadata.namespace","allowed_values":["0"]}
        self.assertTrue(matches_source_filters({"metadata":{"namespace":"0"}},source))
        self.assertFalse(matches_source_filters({"metadata":{"namespace":"2"}},source))
        self.assertFalse(matches_source_filters({"metadata":{}},source))


    def test_wikimedia_attribution_metadata_is_preserved_without_user_ids(self):
        row = {
            "id":"0-1","text":"An illustrative passage with enough words to be a sample",
            "dataset_name":"AyaSourceDataset","sub_dataset_name":"source_subset",
            "task_type":"question-answering","template_id":2,
            "language":"ind","script":"Latn","split":"train",
            "metadata":{
                "authors":[["ContributorName","12345"]],
                "wiki":"id.wikipedia.org","provenance":"dump-file:1",
                "namespace":"0","license":"CC BY-SA 4.0",
                "url":"https://id.wikipedia.org/wiki/Example"
            },
            "user_id":"do-not-copy"
        }
        source = {"source_id":"wm","dataset":"common-pile/wikimedia_filtered",
                  "rights_basis":"item_metadata"}
        record = _source_metadata(row)
        self.assertEqual(record["id"],"0-1")
        self.assertEqual(record["authors"],[["ContributorName","12345"]])
        self.assertEqual(record["wiki"],"id.wikipedia.org")
        self.assertEqual(record["provenance"],"dump-file:1")
        self.assertEqual(record["dataset_name"],"AyaSourceDataset")
        self.assertEqual(record["sub_dataset_name"],"source_subset")
        self.assertEqual(record["task_type"],"question-answering")
        self.assertEqual(record["template_id"],2)
        self.assertEqual(record["language"],"ind")
        self.assertEqual(record["script"],"Latn")
        self.assertEqual(record["split"],"train")
        self.assertNotIn("user_id",record)

    def test_dolly_context_filter_holds_rows_without_source_attribution(self):
        source = {"filter_path":"context","allowed_values":[""]}
        self.assertTrue(matches_source_filters({"context":""},source))
        self.assertFalse(matches_source_filters({"context":"copied source passage"},source))


    def test_provenance_datetime_is_json_serializable(self):
        record = _source_metadata({
            "created":datetime(2024,7,27,16,40,57,324173),
            "metadata":{"authors":[["Contributor","42"]]}
        })
        self.assertEqual(record["created"],"2024-07-27T16:40:57.324173")
        self.assertEqual(json.loads(json.dumps(record)),record)



    def test_scan_limit_does_not_count_unprocessed_extra_row(self):
        source = {
            "source_id":"bounded-scan","dataset":"test/bounded-scan","task":"pretrain",
            "language":"en","text_column":"text","source_url_column":"url",
            "rights_basis":"dataset_card","licenses":["CC BY 4.0"],
            "source_url":"https://example.org/bounded-scan"
        }
        valid_text = (
            "This is a sufficiently detailed sample passage with enough distinct words "
            "to pass the lightweight test quality gate without including URLs or contacts."
        )
        rows = [
            {"text":valid_text,"url":"https://example.org/1"},
            {"text":valid_text + " A second record must remain outside the scan limit.",
             "url":"https://example.org/2"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "active_sources":[source],"deferred_sources":[],"training_approved":False
            }), encoding="utf-8")
            with patch("tier1_import._load_stream", return_value=(iter(rows),"test-revision")):
                with patch("tier1_import._make_detector", return_value=None):
                    report = run(
                        config_path, root / "out", limit_per_source=2,
                        max_scan_per_source=1, min_chars=1, min_words=1
                    )
        self.assertEqual(report["source_reports"][0]["scanned"], 1)
        self.assertEqual(report["source_reports"][0]["accepted_candidates"], 1)
        self.assertEqual(report["candidate_rows_by_source"], {"bounded-scan":1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
