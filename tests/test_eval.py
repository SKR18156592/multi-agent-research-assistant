"""Tests for the report checker and an offline run of the evaluation runner."""
import unittest

from tests import fakes  # must come before any src import
from src.subgraphs import interview
from src import graph
from eval.check_report import check_report
from eval.run_eval import run_topic

interview.fetch_web_search = fakes.fake_web_search
interview.fetch_wikipedia_search = fakes.fake_wikipedia_search

GOOD = """# Title

## Introduction
Intro.

---

First point [1].

Second point [2].

---

## Conclusion
Done.

## Sources
[1] https://a.example/x  
[2] https://b.example/y
"""


class CheckReportTest(unittest.TestCase):
    def test_good_report_passes(self):
        result = check_report(GOOD, ["https://a.example/x", "https://b.example/y"])
        self.assertEqual(result["passed"], result["total"], result["checks"])

    def test_dangling_and_unused_citations(self):
        bad = GOOD.replace("Second point [2].", "Second point [3].")
        checks = check_report(bad)["checks"]
        self.assertFalse(checks["citations_resolve"]["pass"])
        self.assertIn("[3]", checks["citations_resolve"]["detail"])
        self.assertFalse(checks["sources_cited"]["pass"])

    def test_duplicates_numbering_and_coverage(self):
        bad = GOOD.replace("[2] https://b.example/y", "[3] https://a.example/x").replace("Second point [2].", "Second point.")
        checks = check_report(bad)["checks"]
        self.assertFalse(checks["no_duplicate_sources"]["pass"])
        self.assertFalse(checks["numbering"]["pass"])
        self.assertFalse(checks["citation_coverage"]["pass"])

    def test_paragraphs_under_subheadings_count(self):
        report = GOOD.replace("First point [1].", "### A subheading\nFirst point [1].").replace("Second point [2].", "### Another\nSecond point.")
        checks = check_report(report)["checks"]
        self.assertIn("1/2 body paragraphs", checks["citation_coverage"]["detail"])

    def test_untraced_source(self):
        checks = check_report(GOOD, ["https://a.example/x"])["checks"]
        self.assertFalse(checks["sources_traced"]["pass"])
        self.assertIn("b.example", checks["sources_traced"]["detail"])

    def test_www_and_scheme_dont_matter_when_tracing(self):
        retrieved = ["http://www.a.example/x", "https://B.example/y/"]
        self.assertTrue(check_report(GOOD, retrieved)["checks"]["sources_traced"]["pass"])

    def test_missing_sections(self):
        checks = check_report("Just text [1].")["checks"]
        for name in ("has_title", "has_introduction", "has_conclusion", "has_sources"):
            self.assertFalse(checks[name]["pass"], name)


class RunTopicTest(unittest.TestCase):
    def test_collects_retrieved_urls_offline(self):
        report, retrieved, analysts, _ = run_topic(graph.research_assistant_graph, "Test topic", 2)
        self.assertEqual(len(analysts), 2)
        self.assertIn("https://example.com/one", retrieved)
        self.assertIn("https://en.wikipedia.org/wiki/Test", retrieved)
        result = check_report(report, retrieved)
        # The fake report cites example.com/two, which no fake search returns.
        self.assertFalse(result["checks"]["sources_traced"]["pass"])


if __name__ == "__main__":
    unittest.main()
