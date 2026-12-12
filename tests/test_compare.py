"""Offline tests of the single-agent baseline and the judge's order swap. No API is called."""
import unittest
from types import SimpleNamespace

from tests import fakes  # noqa: F401  (must come before any src import)
from eval.baseline import NextSearches, Report, ROUNDS, run_baseline
from eval.check_report import check_report
from eval.compare import combine


class ScriptedLLM:
    def __init__(self):
        self.plans = 0

    def with_structured_output(self, schema):
        llm = self

        class Runner:
            def invoke(self, messages):
                if schema is NextSearches:
                    llm.plans += 1
                    return NextSearches(web_query=f"web {llm.plans}", wikipedia_query=f"wiki {llm.plans}")
                return Report(title="# A Title", introduction="Intro.",
                              body="### Part\nFirst point [2].\n\n### Other\nSecond point [5] and [2].",
                              conclusion="Done.")
        return Runner()


def web(query):
    return f'<Document href="https://web.example/{query.split()[-1]}"/>\nWeb text for {query}\n</Document>'


def wiki(query):
    return f'<Document source="https://en.wikipedia.org/wiki/{query.split()[-1]}" page=""/>\nWiki text\n</Document>'


class BaselineTest(unittest.TestCase):
    def test_same_search_budget_and_a_clean_report(self):
        searches = []
        llm = ScriptedLLM()
        report, retrieved = run_baseline("Topic", llm,
                                         lambda q: searches.append(("web", q)) or web(q),
                                         lambda q: searches.append(("wiki", q)) or wiki(q))
        self.assertEqual(llm.plans, ROUNDS)
        self.assertEqual(len(searches), 2 * ROUNDS)  # 12, same as 3 analysts x 2 turns x 2 tools
        self.assertTrue(report.startswith("# A Title\n\n## Introduction"))
        # Documents 2 and 5 are cited; they become [1] and [2], and only they are listed.
        self.assertIn("First point [1].", report)
        self.assertIn("Second point [2] and [1].", report)
        self.assertEqual(report.split("## Sources\n")[1].count("\n"), 1)
        result = check_report(report, retrieved)
        self.assertEqual(result["passed"], result["total"], result["checks"])


class JudgeOrderTest(unittest.TestCase):
    def verdict(self, **kw):
        base = dict(coverage="tie", depth="tie", clarity="tie", overall="tie")
        return SimpleNamespace(**{**base, **kw})

    def test_a_win_must_hold_in_both_orders(self):
        first = self.verdict(coverage="A", depth="A", clarity="B", overall="A")   # multi was A
        second = self.verdict(coverage="B", depth="A", clarity="A", overall="B")  # multi was B
        self.assertEqual(combine(first, second),
                         {"coverage": "multi", "depth": "tie", "clarity": "single", "overall": "multi"})


if __name__ == "__main__":
    unittest.main()
