import contextlib
import io
import unittest

import demo


def cases(*labels):
    return [(f"T{i}", label, "test case") for i, label in enumerate(labels)]


class RetrievalTests(unittest.TestCase):
    def test_top_hit_and_citation(self):
        self.assertEqual(demo.retrieve(demo.QUESTION)[0][0], "OPS-01")
        text, citation, score = demo.answer(demo.QUESTION)
        self.assertIn("45 days", text)
        self.assertEqual(citation, "[OPS-01: Customer Refunds]")
        self.assertGreaterEqual(score, demo.MIN_SCORE)

    def test_other_questions_hit_the_right_doc(self):
        expected = {
            "How long must passwords be?": "IT-01",
            "What is the hotel limit per night?": "FIN-01",
            "Who approves large purchases?": "FIN-02",
            "How much parental leave do caregivers receive?": "HR-02",
            "How many annual leave days carry over?": "HR-01",
        }
        for question, doc_id in expected.items():
            with self.subTest(question=question):
                self.assertEqual(demo.retrieve(question)[0][0], doc_id)

    def test_removing_the_doc_removes_the_answer(self):
        docs = {k: v for k, v in demo.DOCS.items() if k != "OPS-01"}
        text, citation, _ = demo.answer(demo.QUESTION, docs)
        self.assertNotIn("45", text)
        self.assertNotEqual(citation, "[OPS-01: Customer Refunds]")

    def test_no_source(self):
        for docs in ({}, demo.DOCS):
            text, citation, _ = demo.answer("Where is the cafeteria?", docs)
            self.assertEqual((text, citation), ("No source found.", None))


class DecisionTests(unittest.TestCase):
    def check(self, labels, expected, tried=False, blocker=False):
        result = demo.decide(cases(*labels), tried)
        self.assertEqual(result["recommendation"], expected)
        self.assertEqual(result["blocker"], blocker)
        self.assertEqual(sum(result["counts"].values()), len(labels))
        self.assertTrue(result["reasons"])
        return result

    def test_rag(self):
        self.check(["missing_knowledge", "stale_fact"], "RAG")

    def test_fine_tuning(self):
        self.check(["wrong_format", "inconsistent_style"] * 2, "fine-tuning", tried=True)

    def test_both(self):
        self.check(["stale_fact"] + ["wrong_format"] * 4, "both", tried=True)

    def test_prompt_fix_when_not_yet_tried(self):
        self.check(["wrong_format"] * 10, "prompt fix")

    def test_prompt_fix_when_too_few(self):
        self.check(["inconsistent_style"] * (demo.FINE_TUNE_MIN - 1), "prompt fix", tried=True)

    def test_custom_system_for_access_only(self):
        self.check(["access_control"] * 3, "custom system", blocker=True)

    def test_access_blocker_kept_alongside_rag(self):
        result = self.check(["missing_knowledge", "access_control"], "RAG", blocker=True)
        self.assertIn("permission checks", " ".join(result["reasons"]))

    def test_no_failures(self):
        self.check([], "no change")

    def test_unknown_label(self):
        with self.assertRaises(ValueError):
            demo.decide(cases("vibes"))


class OutputTests(unittest.TestCase):
    def run_main(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            demo.main()
        return out.getvalue()

    def test_output_is_complete_and_deterministic(self):
        first = self.run_main()
        self.assertEqual(first, self.run_main())
        for part in ("[OPS-01: Customer Refunds]", "No source found.", "RAG", "both",
                     "fine-tuning", "prompt fix", "custom system"):
            self.assertIn(part, first)


if __name__ == "__main__":
    unittest.main()
