"""Run the full pipeline on a fixed set of topics and score each report.

This calls the real model and search APIs (OpenAI and Tavily, from .env), so it
costs money: each topic runs about 30 model calls and 6 Tavily searches with
the default 3 analysts and 2 interview turns.

Usage:
    python -m eval.run_eval                      # all topics in eval/topics.json
    python -m eval.run_eval --limit 1            # just the first topic
    python -m eval.run_eval --analysts 2 --out eval/results
    python -m eval.run_eval --rescore eval/results/X.json   # re-check saved reports, no API calls

Analysts are approved automatically (no human feedback), so the human review
step itself is not evaluated here; tests/test_graph.py covers it offline.
"""
import argparse
import datetime as dt
import json
import pathlib
import re
import time
import uuid

from eval.check_report import check_report

HERE = pathlib.Path(__file__).parent
HREF = re.compile(r'<Document (?:href|source)="([^"]+)"')


def run_topic(graph, topic, max_analysts):
    """Run one topic end to end. Returns (final report, retrieved URLs, analysts, seconds)."""
    thread = {"configurable": {"thread_id": str(uuid.uuid4())}}
    retrieved = set()
    start = time.time()

    def collect(chunk):
        # With subgraphs=True each chunk is (namespace, {node: update}).
        _, update = chunk
        for node_update in update.values():
            for doc_block in (node_update or {}).get("context", []) or []:
                retrieved.update(HREF.findall(doc_block))

    for chunk in graph.stream({"topic": topic, "max_analysts": max_analysts}, thread, stream_mode="updates", subgraphs=True):
        collect(chunk)
    analysts = graph.get_state(thread).values.get("analysts", [])
    graph.update_state(thread, {"human_analyst_feedback": None}, as_node="human_feedback")
    for chunk in graph.stream(None, thread, stream_mode="updates", subgraphs=True):
        collect(chunk)
    report = graph.get_state(thread).values.get("final_report", "")
    return report, sorted(retrieved), analysts, time.time() - start


def write_summary(rows, path, stamp, analysts):
    names = sorted({name for r in rows for name in r.get("checks", {})})
    lines = [f"# Evaluation run {stamp}", "", f"{len(rows)} topics, {analysts} analysts each.", "",
             "| Check | Passed |", "| --- | --- |"]
    for name in names:
        passed = sum(1 for r in rows if r.get("checks", {}).get(name, {}).get("pass"))
        lines.append(f"| {name} | {passed}/{len(rows)} |")
    lines.append(f"| analysts_ok | {sum(1 for r in rows if r.get('analysts_ok'))}/{len(rows)} |")
    errors = [r for r in rows if "error" in r]
    if errors:
        lines += ["", "## Errors"] + [f"- {r['topic']}: {r['error']}" for r in errors]
    lines += ["", "## Failed checks"]
    for r in rows:
        for name, c in r.get("checks", {}).items():
            if not c["pass"]:
                lines.append(f"- **{r['topic']}**, {name}: {c['detail']}")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topics", default=str(HERE / "topics.json"))
    parser.add_argument("--analysts", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--rescore", default=None, help="saved results .json to re-check without calling any API")
    args = parser.parse_args()

    if args.rescore:
        path = pathlib.Path(args.rescore)
        rows = json.loads(path.read_text())
        for r in rows:
            if "report" in r:
                r.update(check_report(r["report"], r.get("retrieved_urls")))
        path.write_text(json.dumps(rows, indent=2, default=str))
        write_summary(rows, path.with_suffix(".md"), path.stem, max((r.get("analysts", 0) for r in rows), default=0))
        print(f"Re-scored {path} and wrote {path.with_suffix('.md')}")
        return

    from src.graph import research_assistant_graph  # imported here: it reads .env and builds clients

    topics = json.loads(pathlib.Path(args.topics).read_text())[: args.limit]
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d-%H%M")

    rows = []
    for topic in topics:
        print(f"[*] {topic}")
        try:
            report, retrieved, analysts, seconds = run_topic(research_assistant_graph, topic, args.analysts)
            result = check_report(report, retrieved)
            result.update(topic=topic, seconds=round(seconds, 1), analysts=len(analysts),
                          analysts_ok=len(analysts) == args.analysts, retrieved_urls=retrieved, report=report)
        except Exception as exc:  # keep going: one failed topic is a result too
            result = {"topic": topic, "error": f"{type(exc).__name__}: {exc}", "passed": 0, "total": 0}
        rows.append(result)
        print(f"    {result.get('passed')}/{result.get('total')} checks" + (f"  ERROR {result['error']}" if "error" in result else ""))

    (out_dir / f"{stamp}.json").write_text(json.dumps(rows, indent=2, default=str))

    write_summary(rows, out_dir / f"{stamp}.md", stamp, args.analysts)
    print(f"\nWrote {out_dir / (stamp + '.md')} and .json")


if __name__ == "__main__":
    main()
