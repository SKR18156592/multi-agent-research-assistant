"""Single-agent baseline: same model, same search tools, same search budget, one writer.

The multi-agent pipeline runs 3 analysts x 2 interview turns, and each turn makes one web
search and one Wikipedia search: 12 searches. This baseline gives one agent the same 12:
for ROUNDS rounds it reads what it has found so far and chooses the next web query and
Wikipedia query, then writes the whole report in one call. The report goes through the
same source tidying (src/sources.py) and the same layout as the pipeline's final report,
so eval/check_report.py scores both the same way.

One difference on purpose: the baseline numbers the retrieved documents in code and the
source list is built from them, instead of asking the model to write the list.
"""
import re

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.sources import tidy_sources

ROUNDS = 6
HREF = re.compile(r'<Document (?:href|source)="([^"]+)"[^>]*/>\n(.*?)\n</Document>', re.S)

PLAN_INSTRUCTIONS = """You are researching this topic to write a report: {topic}

Below is everything found so far (it may be empty). Choose the next two searches so the
report covers the topic from several angles (for example economic, technical, social,
regulatory, and opposing views) without repeating earlier searches.

Searches so far:
{queries}

Documents found so far:
{notes}"""

WRITE_INSTRUCTIONS = """You are a technical writer creating a report on this topic: {topic}

Use only the numbered documents below. Cite them in the text as [n], using the document's
number. Every body paragraph must cite at least one document.

Write:
- title: a compelling report title (plain text, no #)
- introduction: about 100 words, no citations needed
- body: the main report in markdown, with ### subheadings, roughly 500 to 700 words
- conclusion: about 100 words

Documents:
{documents}"""


class NextSearches(BaseModel):
    web_query: str = Field(description="Next web search query")
    wikipedia_query: str = Field(description="Next Wikipedia search query")


class Report(BaseModel):
    title: str
    introduction: str
    body: str
    conclusion: str


def parse_documents(blocks):
    """Turn the tools' <Document .../> blocks into a de-duplicated list of (url, text)."""
    docs, seen = [], set()
    for block in blocks:
        for url, text in HREF.findall(block):
            if url not in seen:
                seen.add(url)
                docs.append((url, text.strip()))
    return docs


def assemble(report, docs):
    """Same layout as finalize_report in src/graph.py, then the same source tidying."""
    sources = "\n".join(f"[{i}] {url}" for i, (url, _) in enumerate(docs, 1))
    text = (f"# {report.title.strip().lstrip('# ')}\n\n## Introduction\n{report.introduction.strip()}"
            f"\n\n---\n\n{report.body.strip()}\n\n---\n\n## Conclusion\n{report.conclusion.strip()}")
    text, sources = tidy_sources(text, sources)
    return text + (f"\n\n## Sources\n{sources}" if sources else "")


def run_baseline(topic, llm, web_search, wikipedia_search, rounds=ROUNDS):
    """Return (report, retrieved URLs)."""
    planner = llm.with_structured_output(NextSearches)
    writer = llm.with_structured_output(Report)
    blocks, queries = [], []
    for _ in range(rounds):
        docs = parse_documents(blocks)
        notes = "\n\n".join(f"{url}\n{text[:600]}" for url, text in docs) or "(nothing yet)"
        nxt = planner.invoke([
            SystemMessage(content=PLAN_INSTRUCTIONS.format(topic=topic, queries="\n".join(queries) or "(none)", notes=notes)),
            HumanMessage(content="Choose the next searches."),
        ])
        queries += [f"web: {nxt.web_query}", f"wikipedia: {nxt.wikipedia_query}"]
        blocks += [web_search(nxt.web_query), wikipedia_search(nxt.wikipedia_query)]
    docs = parse_documents(blocks)
    documents = "\n\n".join(f"[{i}] {url}\n{text}" for i, (url, text) in enumerate(docs, 1))
    report = writer.invoke([
        SystemMessage(content=WRITE_INSTRUCTIONS.format(topic=topic, documents=documents)),
        HumanMessage(content="Write the report."),
    ])
    return assemble(report, docs), [url for url, _ in docs]
