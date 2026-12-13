# 🤖 Multi-Agent Research Assistant with LangGraph

> An end-to-end, multi-agent research engine that orchestrates dynamic persona generation, **Human-in-the-Loop (HITL)** editorial steering, concurrent web/academic grounding, and map-reduce report synthesis using **LangGraph**.
> 
> 

---

## 📑 Table of Contents

* [Overview](#-overview)
* [Key Highlights](#-key-highlights)
* [System Architecture](#-system-architecture)
* [Project Layout](#-project-layout)
* [Prerequisites & Tools](#-prerequisites--tools)
* [Quickstart Guide](#-quickstart-guide)
* [Interactive Workflow](#-interactive-workflow)
* [Configuration & Customization](#-configuration--customization)
* [Output Format](#-output-format)
* [Testing & Evaluation](#-testing--evaluation)
* [Limitations](#-limitations)

---

## 🌟 Overview

The **Multi-Agent Research Assistant** automates the deep-dive research lifecycle. Instead of relying on a single prompt-response loop, the system simulates a full research team:

1. **The Lead Editor** breaks down a topic and provisions specialist analyst personas.


2. **The User (HITL)** reviews, refines, approves, or redirects the analyst squad before execution continues.


3. **The Specialists** execute independent parallel subgraphs, grilling simulated domain experts grounded via **Tavily Web Search** and **Wikipedia**.


4. **The Synthesis Engine** executes map-reduce aggregation: the report body, introduction and conclusion are written in parallel from the analysts' memos, then joined with one consolidated source list.



---

## ✨ Key Highlights

| Feature | Implementation | Description |
| --- | --- | --- |
| **Dynamic Personas** | `Pydantic` + Structured Outputs | Generates high-context analyst identities (name, role, affiliation, bias/focus) tailored to themes.|
| **Human-in-the-Loop** | LangGraph `interrupt_before` | Suspends execution to state memory (`MemorySaver`), accepting feedback to rewrite personas on the fly.|
| **Scatter-Gather (Map-Reduce)** | LangGraph `Send()` API | Dispatches isolated interview graphs concurrently for all personas, cutting total latency.|
| **Multi-Source Grounding** | `TavilySearch` + `WikipediaLoader` | Queries both live real-time web results and deep encyclopedic context per interview turn.|
| **Consolidated Citations** | Report-writer prompt | Combines the interview memos and keeps inline references (`[1]`, `[2]`). `src/sources.py` then keeps only the cited sources, merges duplicate URLs and renumbers sources and citations 1..N in code.|

---

## 📐 System Architecture

```mermaid
%%{init: {
  'theme': 'base',
  'themeVariables': {
    'primaryColor': '#1e293b',
    'primaryTextColor': '#f8fafc',
    'primaryBorderColor': '#38bdf8',
    'lineColor': '#94a3b8',
    'secondaryColor': '#0f172a',
    'tertiaryColor': '#1e293b'
  }
}}%%
flowchart TD
    classDef mainNode fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#ffffff;
    classDef decisionNode fill:#0f172a,stroke:#f59e0b,stroke-width:2px,color:#ffffff;
    classDef subNode fill:#334155,stroke:#94a3b8,stroke-width:1px,color:#ffffff;
    classDef ioNode fill:#0369a1,stroke:#38bdf8,stroke-width:2px,color:#ffffff;

    START([Start Pipeline]):::ioNode --> CA[create_analysts<br/><b>Generates Analyst Personas via LLM</b>]:::mainNode
    CA --> HF{human_feedback<br/><b>HITL Interrupt Node</b>}:::decisionNode
    
    HF -- "Feedback Provided" --> CA
    HF -- "Approved (Empty Input)" --> DISPATCH[Send API / Map Step<br/><b>Parallel Execution Dispatcher</b>]:::mainNode
    
    subgraph Parallel_Execution ["<b>Parallel Interview Subgraphs (Send API)</b>"]
        direction TB
        
        subgraph Subgraph_1 ["<b>Analyst 1 (e.g., Technical Specialist)</b>"]
            direction LR
            Q1[Ask Question]:::subNode --> W1[Tavily & Wiki Search]:::subNode --> A1[Expert Answer]:::subNode --> S1[Section Memo]:::subNode
        end

        subgraph Subgraph_2 ["<b>Analyst 2 (e.g., Business Analyst)</b>"]
            direction LR
            Q2[Ask Question]:::subNode --> W2[Tavily & Wiki Search]:::subNode --> A2[Expert Answer]:::subNode --> S2[Section Memo]:::subNode
        end

        subgraph Subgraph_3 ["<b>Analyst 3 (e.g., Startup/Ethics Lead)</b>"]
            direction LR
            Q3[Ask Question]:::subNode --> W3[Tavily & Wiki Search]:::subNode --> A3[Expert Answer]:::subNode --> S3[Section Memo]:::subNode
        end
    end

    DISPATCH --> Subgraph_1
    DISPATCH --> Subgraph_2
    DISPATCH --> Subgraph_3
    
    Subgraph_1 --> REDUCE[Reduce / Map Aggregate]:::mainNode
    Subgraph_2 --> REDUCE
    Subgraph_3 --> REDUCE
    
    subgraph Final_Synthesis ["<b>Parallel Report Sectioning</b>"]
        direction TB
        WI[write_introduction]:::subNode
        WR[write_report / insights]:::subNode
        WC[write_conclusion]:::subNode
    end
    
    REDUCE --> WI
    REDUCE --> WR
    REDUCE --> WC
    
    WI --> FR[finalize_report<br/><b>Reconcile Content + Deduplicate Sources</b>]:::mainNode
    WR --> FR
    WC --> FR
    
    FR --> OUTPUT([Write to final_report.md]):::ioNode
    OUTPUT --> END_NODE([End Pipeline]):::ioNode

```

---

## 📂 Project Layout

```text
multi-agent-research-assistant/
├── .env.example              # Template for API credentials
├── .gitignore                # Ignore patterns (cache, env, checkpoints)
├── README.md                 # System overview and instructions
├── requirements.txt          # Runtime dependencies
├── main.py                   # Terminal interface & execution runner
├── src/
│   ├── config.py             # Model initializations & environment setup
│   ├── models.py             # Pydantic models & LangGraph TypedDict states
│   ├── prompts.py            # System prompts for personas, search, & drafting
│   ├── tools.py              # Search integrations (Tavily & Wikipedia)
│   ├── graph.py              # Core multi-agent StateGraph orchestrator
│   └── subgraphs/
│       └── interview.py      # Independent Q&A interview engine
├── tests/                    # Offline tests with a fake model (no API calls)
└── eval/
    ├── check_report.py       # Rule-based report checks (citations, sources, structure)
    ├── baseline.py           # Single agent with the same tools and search budget
    ├── compare.py            # Runs both systems, records tokens, judges the reports blind
    ├── run_eval.py           # Runs the real pipeline on fixed topics and scores each report
    └── topics.json           # Evaluation topics
```

---

## 🛠 Prerequisites & Tools

* **Python**: Version `3.10` or higher
* **OpenAI API Key**: Used with `gpt-4o-mini` (or standard `gpt-4o`)


* **Tavily API Key**: Real-time web grounding engineered for agentic applications



---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Environment

```bash
# Clone the repository
git clone https://github.com/SKR18156592/multi-agent-research-assistant.git
cd multi-agent-research-assistant

# Create virtual environment
python -m venv venv

# Activate virtual environment
# macOS/Linux:
source venv/bin/activate
# Windows:
# venv\Scripts\activate

```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt

```

### 3. Configure API Credentials

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env

```

Edit `.env`:

```env
OPENAI_API_KEY="your-openai-api-key"
TAVILY_API_KEY="your-tavily-api-key"
OPENAI_MODEL="gpt-4o-mini"

```

### 4. Run the Engine

```bash
python main.py

```

---

## 💬 Interactive Workflow

```text
Enter research topic: The impact of Small Language Models (SLMs) in on-device AI

[+] Initializing analyst generation for: 'The impact of Small Language Models (SLMs) in on-device AI'...

Generated 3 Analyst Personas:
- Dr. Kevin Vance (Edge Compute Engineer | Embedded Systems Corp.)
  Focus: Hardware acceleration, memory limits, and NPU performance benchmarks.

- Priya Sharma (Product Lead | NextGen Mobile AI)
  Focus: Battery life consumption, latency in real-time UX, and app adoption.

- Marcus Brody (Cybersecurity & Compliance Director | EdgeSec)
  Focus: Local data privacy, on-device encryption, and vulnerability to extraction attacks.

Provide feedback on personas (Press Enter to approve & continue): 

```

### Human-in-the-Loop Options:

* **To Approve**: Press **Enter** on an empty line. The system immediately kicks off the concurrent interview pipelines.


* **To Steer / Modify**: Type specific instructions.


```text
> Replace the product lead with an open-source model optimization researcher specializing in quantization (GGUF/AWQ).

```


The LLM updates the personas to match your feedback and displays them again for confirmation.



---

## ⚙️ Configuration & Customization

* **Adjust Persona Count**: Edit `max_analysts = 3` inside `main.py` to scale your specialist team up or down.


* **Interview Turns**: In `src/subgraphs/interview.py`, set `max_num_turns` (default: `2`) to expand the depth of questions per analyst.


* **Search Density**: Adjust `max_results` in `src/tools.py` for `TavilySearch` (default: `3`) or `load_max_docs` for `WikipediaLoader` (default: `2`).


* **Model Selection**: Switch between `gpt-4o-mini` and `gpt-4o` in `.env` or `src/config.py`.



---

## 📄 Output Format

Upon pipeline completion, the synthesized document is written to `final_report.md`:

```markdown
# [Dynamic Engaging Title Generated from Topic]

## Introduction
[Crisp ~100-word overview previewing key takeaways from all domains]

---

[Body: synthesis of the evidence from each analyst's interview memo]
- Cross-examination of technical performance [1]
- Economic and operational trade-offs [2]
- Regulatory compliance and risk analysis [3]

---

## Conclusion
[Executive synthesis framing future outlook and strategic roadmap]

## Sources
[1] https://tavily.com/...
[2] https://en.wikipedia.org/...
[3] https://docs.langchain.com/...

```

---

## 🧪 Testing & Evaluation

**Offline tests** check the graph's control flow with a fake model and fake search tools, so they run in under a second, need no API keys and cost nothing. They also make sure `.env` is never loaded:

```bash
python -m unittest discover -s tests -t .
```

They cover the pause for human review, regenerating analysts after feedback, one interview and one section per analyst, two searches (web and Wikipedia) per interview turn, the final report layout, source tidying (uncited sources dropped, duplicates merged, renumbering), the report writer's retry when citations are dropped, when an interview stops, and the report checker itself.

**Report checks** score a finished report without any API calls:

```bash
python -m eval.check_report final_report.md
```

They check that the report has its title, Introduction, Conclusion and Sources; that every `[n]` citation has a matching source and every source is cited; that sources are numbered 1..N with no duplicate URLs; and that at least 80% of body paragraphs cite a source.

**Full evaluation** runs the real pipeline on the topics in `eval/topics.json`, approves the analysts automatically, and adds one more check: every URL in the Sources list must have been returned by a Tavily or Wikipedia search during that run.

```bash
python -m eval.run_eval --limit 1   # one topic; drop --limit for all five
```

This uses your OpenAI and Tavily keys, so it costs money: roughly 30 model calls and 6 web searches per topic with the defaults. Results are written to `eval/results/` as JSON and a Markdown summary. To re-check saved reports after changing the checks, without any API calls:

```bash
python -m eval.run_eval --rescore eval/results/<run>.json
```

**Results so far:**

| Run | Topics | Checks passed | What changed |
| --- | --- | --- | --- |
| [2026-12-12-1906](eval/results/2026-12-12-1906.md) | 1 | 8/10 | First run. 10 of 16 listed sources were never cited; 6 of 8 body paragraphs cited a source. |
| [2026-12-12-1915](eval/results/2026-12-12-1915.md) | 5 | 50/50 | Sources tidied in code; the report writer no longer writes its own summary or conclusion paragraphs. Each report took 45–54 seconds. First scored 49/50: one listed URL had lost its `www.`, so the checker now ignores `www.` and the scheme when tracing. |

Five topics is a small sample, and in two reports exactly 4 of 5 body paragraphs cited a source, right at the 80% line.

**Compared with a single agent.** `eval/baseline.py` gives one agent the same model, the same two search tools and the same 12 searches, and has it write the report in one call. Its output goes through the same source tidying and the same checks. `eval/compare.py` runs both on the five topics and asks a judge model (gpt-4o) which report is better. The judge doesn't know which system wrote which report, and sees each pair twice with the order swapped. A system only wins a criterion if it wins in both orders.

```bash
python -m eval.compare        # costs money: both systems plus the judge, on all five topics
```

Two runs, both on the same five topics (multi-agent / single agent):

| | [compare-2026-12-12-2105](eval/results/compare-2026-12-12-2105.md) | [compare-2026-12-13-1221](eval/results/compare-2026-12-13-1221.md) |
| --- | --- | --- |
| Checks passed | 48/50 / 50/50 | 50/50 / 50/50 |
| Tokens per report | 59,394 / 21,625 | 59,440 / 21,482 |
| Model calls per report | 31 / 7 | 31 / 7 |
| Seconds per report | 48 / 60 | 50 / 64 |
| Judge, overall | 0 / 2 wins (3 ties) | 0 / 3 wins (2 ties) |
| Judge, clarity | 0 / 4 wins (1 tie) | 0 / 5 wins |

On these topics the multi-agent pipeline wasn't better. Across both runs the judge never preferred the multi-agent report overall, and it only preferred it on a single criterion, once (depth, on remote work, in the second run). The single agent used about a third of the tokens. The multi-agent pipeline is faster only because its interviews run in parallel.

In the first run, one multi-agent report (solid-state batteries) came back with no citations and no source list at all, because the report writer dropped them. The citation retry was added after that run. In the second run every report kept its citations on the first attempt: each multi-agent run made the usual 31 model calls, and a retry would have added at least one more. So the retry did not fire, and it has still only been tested offline.

Caveats: five topics; one judge model, which picked the same slot in both orders in 7 of 20 verdicts in the first run and 1 of 20 in the second (counted as ties); and the baseline numbers its documents in code, while the pipeline's report writer still merges the analysts' sources itself.

The checks are rule-based: they catch broken or invented citations and missing sections, but they do not judge whether a cited source actually supports the sentence that cites it.

---

## ⚠️ Limitations

* **Checkpoints live in memory** (`MemorySaver`), so a paused session is lost when the process exits.
* **No retries**: a failed model or search call stops the run.
* **Whether a source supports its sentence is not checked.** Citations are verified to exist and to come from a real search, not to back up the claim.
* **The multi-agent design has not beaten a single agent.** On five topics, one agent with the same tools and search budget did as well or better for about a third of the tokens (see above). The analyst personas and human review are the parts a single agent doesn't offer.
* **The report writer can drop every citation.** It happened on 1 of 5 topics in the first comparison run. `write_report` now checks for `[n]` citations and a `## Sources` list. If they are missing and the memos had citations, it asks again with a reminder, up to 3 attempts. In the second run all five reports kept their citations on the first attempt, so the retry did not fire. It is covered by offline tests only.

A longer write-up is in the [case study](https://sumankumarraj-portfolio.vercel.app/projects/multi-agent-research-assistant.html).
