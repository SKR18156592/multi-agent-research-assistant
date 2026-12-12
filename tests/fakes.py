"""Offline stand-ins for the LLM and the search tools, so tests never call an API.

Import this module before anything from ``src``: it stops ``.env`` from loading
real keys and swaps ``get_llm`` for a scripted fake.
"""
import os
import re

import dotenv

# Never load the real .env in tests, and give the clients dummy keys.
dotenv.load_dotenv = lambda *args, **kwargs: False
os.environ["OPENAI_API_KEY"] = "test-not-a-real-key"
os.environ["TAVILY_API_KEY"] = "tvly-test-not-a-real-key"
os.environ.pop("LANGCHAIN_API_KEY", None)
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

from langchain_core.messages import AIMessage  # noqa: E402

from src import config  # noqa: E402
from src.models import Analyst, Perspectives, SearchQuery  # noqa: E402


class FakeLLM:
    """Answers each prompt in src/prompts.py with a short, predictable reply."""

    def __init__(self):
        self.calls = []

    def with_structured_output(self, schema):
        return _Structured(self, schema)

    def invoke(self, messages):
        system = messages[0].content
        last = messages[-1].content if len(messages) > 1 else ""
        if system.startswith("You are an analyst tasked with interviewing"):
            self.calls.append("question")
            return AIMessage(content="Hi, I'm an analyst. What changed recently?")
        if system.startswith("You are an expert being interviewed"):
            self.calls.append("answer")
            return AIMessage(content="It changed a lot [1].\n\n[1] https://example.com/one")
        if system.startswith("You are an expert technical writer"):
            self.calls.append("section")
            focus = re.search(r"focus area of the analyst: \n(.*?)\n", system)
            title = focus.group(1).strip() if focus else "Section"
            return AIMessage(content=f"## {title}\n### Summary\nA finding [1].\n\n### Sources\n[1] https://example.com/one")
        if system.startswith("You are a technical writer creating a report"):
            self.calls.append("report")
            return AIMessage(content="## Insights\nCombined finding [1] and another [2].\n\n## Sources\n[1] https://example.com/one  \n[2] https://example.com/two")
        if system.startswith("You are a technical writer finishing a report"):
            if "introduction" in last:
                self.calls.append("introduction")
                return AIMessage(content="# A Title\n\n## Introduction\nWhy this matters.")
            self.calls.append("conclusion")
            return AIMessage(content="## Conclusion\nWhat it means.")
        raise AssertionError(f"FakeLLM got an unexpected prompt: {system[:60]!r}")


class _Structured:
    def __init__(self, llm, schema):
        self.llm = llm
        self.schema = schema

    def invoke(self, messages):
        system = messages[0].content
        if self.schema is Perspectives:
            self.llm.calls.append("analysts")
            count = int(re.search(r"Pick the top (\d+) themes", system).group(1))
            feedback = re.search(r"provided to guide creation of the analysts: \n(.*?)\n", system)
            tag = "revised" if feedback and feedback.group(1).strip() not in ("", "None") else "first"
            return Perspectives(analysts=[
                Analyst(affiliation="Lab", name=f"Analyst {i} ({tag})", role="Researcher", description=f"Focus {i}")
                for i in range(1, count + 1)
            ])
        if self.schema is SearchQuery:
            self.llm.calls.append("query")
            return SearchQuery(search_query="test query")
        raise AssertionError(f"unexpected schema {self.schema}")


FAKE_LLM = FakeLLM()
config.get_llm = lambda: FAKE_LLM

SEARCHES = []


def fake_web_search(query):
    SEARCHES.append(("web", query))
    return '<Document href="https://example.com/one"/>\nWeb text\n</Document>'


def fake_wikipedia_search(query):
    SEARCHES.append(("wikipedia", query))
    return '<Document source="https://en.wikipedia.org/wiki/Test" page=""/>\nWiki text\n</Document>'
