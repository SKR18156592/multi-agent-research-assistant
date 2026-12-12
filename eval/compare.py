"""Compare the multi-agent pipeline with the single-agent baseline on the same topics.

This calls the real APIs (OpenAI and Tavily, from .env), so it costs money.

For each topic it runs both systems, records time and tokens, scores both reports with
eval/check_report.py, and asks a judge model which report is better. The judge sees the
two reports without knowing which system wrote which, and judges each pair twice with
the order swapped: a system wins a criterion only if it wins in both orders, otherwise
that criterion is a tie. This cancels the judge's preference for the first or second slot.

Usage:
    python -m eval.compare                        # all topics in eval/topics.json
    python -m eval.compare --limit 1 --judge gpt-4o
"""
import argparse
import datetime as dt
import json
import pathlib
import time

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from eval.check_report import check_report

HERE = pathlib.Path(__file__).parent
CRITERIA = ("coverage", "depth", "clarity", "overall")

JUDGE_INSTRUCTIONS = """You are reviewing two research reports on the same topic: {topic}

Compare them on:
- coverage: how many distinct, relevant angles of the topic the report covers
- depth: how specific and substantive the content is (concrete facts, figures, mechanisms) rather than generic
- clarity: how well organised and readable it is
- overall: which report you would rather hand to a reader who needs to understand the topic

Length alone is not a reason to prefer a report. For each criterion answer A, B or tie.

Report A:
<report>
{a}
</report>

Report B:
<report>
{b}
</report>"""


class Verdict(BaseModel):
    coverage: str = Field(description="A, B or tie")
    depth: str = Field(description="A, B or tie")
    clarity: str = Field(description="A, B or tie")
    overall: str = Field(description="A, B or tie")
    reason: str = Field(description="Two or three sentences explaining the overall choice")


def strip_sources(report):
    return report.split("\n## Sources")[0]


def judge_pair(judge, topic, multi, single):
    """Return per-criterion winners ('multi', 'single' or 'tie') and the judge's reasons."""
    structured = judge.with_structured_output(Verdict)
    def ask(a, b):
        return structured.invoke([SystemMessage(content=JUDGE_INSTRUCTIONS.format(topic=topic, a=strip_sources(a), b=strip_sources(b))),
                                  HumanMessage(content="Compare the two reports.")])
    first = ask(multi, single)    # multi is A
    second = ask(single, multi)   # multi is B
    raw = {c: [getattr(first, c), getattr(second, c)] for c in CRITERIA}
    return combine(first, second), [first.reason, second.reason], raw


def combine(first, second):
    """first: multi was A; second: multi was B. A side wins only if it wins in both orders."""
    names = {"a": "multi", "b": "single"}
    swapped = {"a": "single", "b": "multi"}
    out = {}
    for c in CRITERIA:
        one = names.get(getattr(first, c).strip().lower())
        two = swapped.get(getattr(second, c).strip().lower())
        out[c] = one if one and one == two else "tie"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topics", default=str(HERE / "topics.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--analysts", type=int, default=3)
    parser.add_argument("--judge", default="gpt-4o")
    parser.add_argument("--out", default=str(HERE / "results"))
    args = parser.parse_args()

    from langchain_community.callbacks import get_openai_callback
    from langchain_openai import ChatOpenAI
    from src.config import get_llm
    from src.graph import research_assistant_graph
    from src.tools import fetch_web_search, fetch_wikipedia_search
    from eval.baseline import run_baseline
    from eval.run_eval import run_topic

    llm = get_llm()
    judge = ChatOpenAI(model=args.judge, temperature=0)
    topics = json.loads(pathlib.Path(args.topics).read_text())[: args.limit]
    rows = []
    for topic in topics:
        print(f"[*] {topic}")
        row = {"topic": topic}
        with get_openai_callback() as cb:
            report, retrieved, _, seconds = run_topic(research_assistant_graph, topic, args.analysts)
        row["multi"] = {"seconds": round(seconds, 1), "tokens": cb.total_tokens, "llm_calls": cb.successful_requests,
                        "report": report, "retrieved_urls": retrieved, **check_report(report, retrieved)}
        start = time.time()
        with get_openai_callback() as cb:
            report, retrieved = run_baseline(topic, llm, fetch_web_search, fetch_wikipedia_search)
        row["single"] = {"seconds": round(time.time() - start, 1), "tokens": cb.total_tokens, "llm_calls": cb.successful_requests,
                         "report": report, "retrieved_urls": retrieved, **check_report(report, retrieved)}
        row["judge"], row["judge_reasons"], row["judge_raw"] = judge_pair(judge, topic, row["multi"]["report"], row["single"]["report"])
        for k in ("multi", "single"):
            r = row[k]
            print(f"    {k:6s} {r['passed']}/{r['total']} checks, {r['words']} words, {r['tokens']} tokens, {r['llm_calls']} calls, {r['seconds']} s")
        print(f"    judge: {row['judge']}")
        rows.append(row)

    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stamp = "compare-" + dt.datetime.now().strftime("%Y-%m-%d-%H%M")
    (out / f"{stamp}.json").write_text(json.dumps(rows, indent=2, default=str))
    write_summary(rows, out / f"{stamp}.md", stamp, args.judge)
    print(f"\nWrote {out / (stamp + '.md')} and .json")


def write_summary(rows, path, stamp, judge_model):
    n = len(rows)
    avg = lambda k, f: sum(r[k][f] for r in rows) / n
    lines = [f"# Multi-agent vs single agent: {stamp}", "",
             f"{n} topics. Same model, same search tools, 12 searches each. Judge: {judge_model}, both orders.", "",
             "| | Multi-agent | Single agent |", "| --- | --- | --- |"]
    for label, f, fmt in [("Checks passed", "passed", "{:.0f}"), ("Words", "words", "{:.0f}"),
                          ("Tokens", "tokens", "{:,.0f}"), ("Model calls", "llm_calls", "{:.0f}"), ("Seconds", "seconds", "{:.0f}")]:
        if f == "passed":
            cells = [f"{sum(r[k]['passed'] for r in rows)}/{sum(r[k]['total'] for r in rows)}" for k in ("multi", "single")]
        else:
            cells = [fmt.format(avg(k, f)) + " avg" for k in ("multi", "single")]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    lines += ["", "| Judge criterion | Multi-agent wins | Single agent wins | Tie |", "| --- | --- | --- | --- |"]
    for c in CRITERIA:
        w = [r["judge"][c] for r in rows]
        lines.append(f"| {c} | {w.count('multi')} | {w.count('single')} | {w.count('tie')} |")
    same_slot = sum(1 for r in rows for c in CRITERIA
                    if r["judge_raw"][c][0].strip().lower() == r["judge_raw"][c][1].strip().lower() in ("a", "b"))
    lines += ["", f"Position bias: in {same_slot} of {n * len(CRITERIA)} criterion verdicts the judge picked the same slot "
              "(A or B) in both orders, i.e. it preferred a position, not a report. Those count as ties."]
    lines += ["", "## Per topic", ""]
    for r in rows:
        lines.append(f"- **{r['topic']}**: overall {r['judge']['overall']}; checks multi {r['multi']['passed']}/{r['multi']['total']}, "
                     f"single {r['single']['passed']}/{r['single']['total']}")
        for k in ("multi", "single"):
            for name, c in r[k].get("checks", {}).items():
                if not c["pass"]:
                    lines.append(f"  - {k} failed {name}: {c['detail']}")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
