"""Rule-based checks for a finished research report. No API calls, no dependencies.

Usage:
    python -m eval.check_report final_report.md

The checks cover what can be verified without a judge model:
  structure   - title, Introduction, Conclusion and Sources sections are present
  citations   - every [n] in the text has a matching source, and every source is cited
  sources     - no duplicate URLs, numbering runs 1..N
  coverage    - share of body paragraphs that carry at least one citation
  traced      - (optional) every listed URL was actually returned by a search
"""
import json
import re
import sys

CITATION = re.compile(r"\[(\d+)\]")
SOURCE_LINE = re.compile(r"^\s*\[(\d+)\]\s*(\S.*?)\s*$")
URL = re.compile(r"https?://[^\s)>\]]+")


def split_report(report):
    """Return (text before ## Sources, list of (number, source text))."""
    if "\n## Sources" in report:
        body, _, tail = report.partition("\n## Sources")
    else:
        body, tail = report, ""
    sources = []
    for line in tail.splitlines():
        m = SOURCE_LINE.match(line)
        if m:
            sources.append((int(m.group(1)), m.group(2).rstrip()))
    return body, sources


def normalise_url(url):
    """Compare URLs loosely: case, scheme, a leading www. and trailing punctuation don't matter."""
    url = url.rstrip(".,;/").lower()
    url = re.sub(r"^https?://", "", url)
    return url.removeprefix("www.")


def check_report(report, retrieved_urls=None):
    body, sources = split_report(report)
    results = {}

    def add(name, passed, detail):
        results[name] = {"pass": bool(passed), "detail": detail}

    add("has_title", re.search(r"^# \S", report, re.M), "starts with a # title")
    add("has_introduction", "## Introduction" in report, "## Introduction section")
    add("has_conclusion", "## Conclusion" in report, "## Conclusion section")
    add("has_sources", bool(sources), f"{len(sources)} sources listed")

    cited = {int(n) for n in CITATION.findall(body)}
    listed = [n for n, _ in sources]
    missing = sorted(cited - set(listed))
    unused = sorted(set(listed) - cited)
    add("citations_resolve", not missing, f"cited but not listed: {missing}" if missing else "every citation has a source")
    add("sources_cited", not unused, f"listed but never cited: {unused}" if unused else "every source is cited")
    add("numbering", listed == list(range(1, len(listed) + 1)), f"source numbers: {listed}")

    urls = [normalise_url(u) for _, text in sources for u in URL.findall(text)]
    dupes = sorted({u for u in urls if urls.count(u) > 1})
    add("no_duplicate_sources", not dupes, f"duplicates: {dupes}" if dupes else "no duplicate URLs")

    # Paragraphs of the main body (between the two --- rules finalize_report adds).
    parts = body.split("\n---\n")
    main = parts[1] if len(parts) >= 3 else body
    # A block can start with a heading line and carry its text underneath ("### Topic\nText [1]"),
    # so drop heading lines rather than whole blocks.
    paragraphs = []
    for block in main.split("\n\n"):
        text = "\n".join(line for line in block.strip().splitlines() if not line.lstrip().startswith("#")).strip()
        if text:
            paragraphs.append(text)
    with_cite = [p for p in paragraphs if CITATION.search(p)]
    share = len(with_cite) / len(paragraphs) if paragraphs else 0.0
    uncited = [p[:80] for p in paragraphs if not CITATION.search(p)]
    add("citation_coverage", share >= 0.8, f"{len(with_cite)}/{len(paragraphs)} body paragraphs cite a source ({share:.0%}); without: {uncited}")

    if retrieved_urls is not None:
        found = {normalise_url(u) for u in retrieved_urls}
        untraced = sorted(u for u in set(urls) if u not in found)
        add("sources_traced", not untraced, f"not returned by any search: {untraced}" if untraced else "every listed URL came from a search result")

    words = len(re.findall(r"\w+", body))
    return {"passed": sum(r["pass"] for r in results.values()), "total": len(results), "words": words, "checks": results}


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    with open(argv[1], encoding="utf-8") as f:
        result = check_report(f.read())
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] == result["total"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
