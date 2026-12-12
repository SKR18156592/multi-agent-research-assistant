"""Offline tests of the research graph's control flow. No API is called."""
import unittest
import uuid

from tests import fakes  # must come before any src import
from langchain_core.messages import AIMessage, HumanMessage

from src.subgraphs import interview
from src import graph
from src.sources import tidy_sources

interview.fetch_web_search = fakes.fake_web_search
interview.fetch_wikipedia_search = fakes.fake_wikipedia_search


def new_thread():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def run_to_review(thread, topic="Test topic", max_analysts=3):
    for _ in graph.research_assistant_graph.stream({"topic": topic, "max_analysts": max_analysts}, thread, stream_mode="values"):
        pass
    return graph.research_assistant_graph.get_state(thread)


def approve_and_finish(thread):
    graph.research_assistant_graph.update_state(thread, {"human_analyst_feedback": None}, as_node="human_feedback")
    for _ in graph.research_assistant_graph.stream(None, thread, stream_mode="updates"):
        pass
    return graph.research_assistant_graph.get_state(thread)


class GraphTest(unittest.TestCase):
    def setUp(self):
        fakes.FAKE_LLM.calls.clear()
        fakes.SEARCHES.clear()

    def test_pauses_for_human_review_after_creating_analysts(self):
        state = run_to_review(new_thread(), max_analysts=3)
        self.assertEqual(state.next, ("human_feedback",))
        self.assertEqual(len(state.values["analysts"]), 3)
        self.assertNotIn("interview", fakes.FAKE_LLM.calls)
        self.assertEqual(fakes.SEARCHES, [])

    def test_feedback_regenerates_analysts_and_pauses_again(self):
        thread = new_thread()
        run_to_review(thread, max_analysts=2)
        graph.research_assistant_graph.update_state(thread, {"human_analyst_feedback": "Add a regulator"}, as_node="human_feedback")
        for _ in graph.research_assistant_graph.stream(None, thread, stream_mode="values"):
            pass
        state = graph.research_assistant_graph.get_state(thread)
        self.assertEqual(state.next, ("human_feedback",))
        self.assertTrue(all("(revised)" in a.name for a in state.values["analysts"]))
        self.assertEqual(fakes.FAKE_LLM.calls.count("analysts"), 2)

    def test_one_interview_and_section_per_analyst(self):
        thread = new_thread()
        run_to_review(thread, max_analysts=3)
        state = approve_and_finish(thread)
        self.assertEqual(state.next, ())
        self.assertEqual(len(state.values["sections"]), 3)
        # Two turns per interview by default, each searching the web and Wikipedia.
        self.assertEqual(fakes.FAKE_LLM.calls.count("question"), 6)
        self.assertEqual(fakes.FAKE_LLM.calls.count("answer"), 6)
        self.assertEqual(sum(1 for kind, _ in fakes.SEARCHES if kind == "web"), 6)
        self.assertEqual(sum(1 for kind, _ in fakes.SEARCHES if kind == "wikipedia"), 6)
        # Report, introduction and conclusion are each written once.
        for step in ("report", "introduction", "conclusion"):
            self.assertEqual(fakes.FAKE_LLM.calls.count(step), 1, step)

    def test_final_report_layout(self):
        thread = new_thread()
        run_to_review(thread, max_analysts=1)
        report = approve_and_finish(thread).values["final_report"]
        self.assertTrue(report.startswith("# A Title\n\n## Introduction"))
        self.assertNotIn("## Insights", report)
        self.assertLess(report.index("## Conclusion"), report.index("## Sources"))
        self.assertEqual(report.count("## Sources"), 1)
        self.assertTrue(report.rstrip().endswith("https://example.com/two"))


class FinalizeReportTest(unittest.TestCase):
    def test_moves_sources_to_the_end(self):
        out = graph.finalize_report({
            "introduction": "# T\n\n## Introduction\nI",
            "content": "## Insights\nBody [1]\n## Sources\n[1] https://a.example",
            "conclusion": "## Conclusion\nC",
        })["final_report"]
        self.assertEqual(out, "# T\n\n## Introduction\nI\n\n---\n\nBody [1]\n\n---\n\n## Conclusion\nC\n\n## Sources\n[1] https://a.example  ")

    def test_report_without_sources(self):
        out = graph.finalize_report({"introduction": "I", "content": "## Insights\nBody", "conclusion": "C"})["final_report"]
        self.assertEqual(out, "I\n\n---\n\nBody\n\n---\n\nC")


    def test_drops_uncited_sources_and_renumbers(self):
        out = graph.finalize_report({
            "introduction": "# T\n\n## Introduction\nI",
            "content": "## Insights\nFirst [3]. Second [1][3].\n## Sources\n[1] https://a.example\n[2] https://unused.example\n[3] https://c.example",
            "conclusion": "## Conclusion\nC",
        })["final_report"]
        body, sources = out.split("## Sources\n")
        self.assertIn("First [1]. Second [2][1].", body)
        self.assertEqual(sources, "[1] https://c.example  \n[2] https://a.example  ")


class WriteReportRetryTest(unittest.TestCase):
    STATE = {"topic": "T", "sections": ["## Memo\nA finding [1].\n\n### Sources\n[1] https://a.example"]}

    def scripted(self, *replies):
        calls = []
        class LLM:
            def invoke(self, messages):
                calls.append(messages)
                return AIMessage(content=replies[len(calls) - 1])
        return LLM(), calls

    def run_with(self, llm, state=None):
        original = graph.llm
        graph.llm = llm
        try:
            return graph.write_report(state or self.STATE)["content"]
        finally:
            graph.llm = original

    def test_retries_when_citations_are_dropped(self):
        llm, calls = self.scripted("## Insights\nNo citations here.", "## Insights\nCited [1].\n\n## Sources\n[1] https://a.example")
        self.assertIn("[1]", self.run_with(llm))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][-1].content, graph.CITATION_REMINDER)

    def test_gives_up_after_three_attempts(self):
        llm, calls = self.scripted("no cites", "still none", "none again", "never asked")
        self.assertEqual(self.run_with(llm), "none again")
        self.assertEqual(len(calls), graph.MAX_REPORT_ATTEMPTS)

    def test_no_retry_when_the_report_is_fine(self):
        llm, calls = self.scripted("## Insights\nCited [1].\n\n## Sources\n[1] https://a.example")
        self.run_with(llm)
        self.assertEqual(len(calls), 1)

    def test_no_retry_when_the_memos_had_no_citations(self):
        llm, calls = self.scripted("## Insights\nNothing to cite.")
        self.run_with(llm, {"topic": "T", "sections": ["## Memo\nNo sources found."]})
        self.assertEqual(len(calls), 1)


class TidySourcesTest(unittest.TestCase):
    def test_merges_duplicate_urls(self):
        text, block = tidy_sources("A [1]. B [2]. C [1][2].", "[1] https://a.example/\n[2] https://A.example")
        self.assertEqual(text, "A [1]. B [1]. C [1].")
        self.assertEqual(block, "[1] https://a.example/  ")

    def test_removes_citations_without_a_source(self):
        text, block = tidy_sources("A [1]. B [7].", "[1] https://a.example")
        self.assertEqual(text, "A [1]. B.")
        self.assertEqual(block, "[1] https://a.example  ")

    def test_nothing_cited_leaves_no_sources(self):
        self.assertEqual(tidy_sources("No citations.", "[1] https://a.example"), ("No citations.", ""))


class RouteMessagesTest(unittest.TestCase):
    def expert(self, text="answer"):
        msg = AIMessage(content=text)
        msg.name = "expert"
        return msg

    def test_stops_after_max_turns(self):
        msgs = [HumanMessage(content="q1"), self.expert(), HumanMessage(content="q2"), self.expert()]
        self.assertEqual(interview.route_messages({"messages": msgs, "max_num_turns": 2}), "save_interview")
        self.assertEqual(interview.route_messages({"messages": msgs, "max_num_turns": 3}), "ask_question")

    def test_stops_when_the_analyst_says_thank_you(self):
        msgs = [AIMessage(content="Thank you so much for your help!"), self.expert()]
        self.assertEqual(interview.route_messages({"messages": msgs, "max_num_turns": 5}), "save_interview")


if __name__ == "__main__":
    unittest.main()
