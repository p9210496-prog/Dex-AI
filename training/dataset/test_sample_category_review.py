import unittest
from sample_category_review import sample_rows


class CategoryReviewSamplingTests(unittest.TestCase):
    def test_samples_requested_count_per_category(self):
        rows = [
            {"domain_category": "general_or_unclassified", "text": f"general {i}"}
            for i in range(35)
        ] + [
            {"domain_category": "mixed_or_uncertain", "text": f"mixed {i}"}
            for i in range(32)
        ]
        rows += [
            {"domain_category": "news", "text": f"news {i}"}
            for i in range(31)
        ] + [
            {"domain_category": "encyclopedia_reference", "text": f"reference {i}"}
            for i in range(33)
        ]
        selected, available = sample_rows(rows, per_category=30, seed=7)
        self.assertEqual(len(selected), 120)
        self.assertEqual(available["general_or_unclassified"], 35)
        self.assertEqual(available["mixed_or_uncertain"], 32)
        self.assertEqual(available["news"], 31)
        self.assertEqual(available["encyclopedia_reference"], 33)

    def test_sampling_is_reproducible(self):
        rows = [{"domain_category": "general_or_unclassified", "text": str(i)}
                for i in range(40)]
        first, _ = sample_rows(rows, categories=("general_or_unclassified",), seed=99)
        second, _ = sample_rows(rows, categories=("general_or_unclassified",), seed=99)
        self.assertEqual(
            [row["text"] for row in first],
            [row["text"] for row in second],
        )

    def test_review_fields_are_pending_and_source_is_preserved(self):
        rows = [{"domain_category": "general_or_unclassified",
                 "text": "sample", "source": "dataset-x"}]
        selected, _ = sample_rows(rows, categories=("general_or_unclassified",))
        self.assertEqual(selected[0]["source"], "dataset-x")
        self.assertEqual(selected[0]["human_review_status"], "pending")
        self.assertEqual(selected[0]["human_review_decision"], "")

    def test_missing_category_is_not_sampled(self):
        selected, available = sample_rows([{"text": "no label"}])
        self.assertEqual(selected, [])
        self.assertEqual(available["general_or_unclassified"], 0)


if __name__ == "__main__":
    unittest.main()
