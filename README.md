# Customs Doc Agent

A small agentic RAG + tool-calling system, built specifically to demonstrate the core
skills listed in the PDA "Agentic Systems Engineer" posting -- using customs/tariff
domain knowledge as the subject matter since that's genuine background, not borrowed.

**This project uses only synthetic/generic customs knowledge written for this demo
(see `data/customs_docs.json`) -- it contains no proprietary data, logic, or systems from
any employer.** Keep it that way if you extend it.

## What it does

Ask it things like:
- "What documents do I need to import restricted goods?" -- retrieves from the doc set,
  cites which source document the answer came from
- "Calculate duty for HS code 6109 with a customs value of 2000" -- calls a read-only
  calculation tool directly, no approval needed
- "Submit a declaration for HS code 6109, value 2000, declarant Acme Imports" -- this one
  **pauses and asks you to approve it** before anything happens. That pause is the point.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your free Groq key: https://console.groq.com/keys
python cli.py
```

Retrieval runs on a local TF-IDF index (scikit-learn, no download, no GPU/torch needed)
by default -- you'll see a log line confirming `tfidf` mode on first run. If you want
the real embedding-model search instead, optionally run
`pip install -r requirements-optional.txt` afterward (this pulls in `sentence-transformers`
+ `torch`, which can fail to resolve on some Python versions/platforms -- safe to skip).

## Run the eval set

```bash
python eval.py
```

Scores two things per test case: whether the agent called the *right* tool, and whether
the approval gate fired *only* when it should have (i.e. never for the safe tools, always
for `submit_declaration`).

## How this maps to the job posting

| Posting requirement | Where it is in this code |
|---|---|
| Select agent design, build with a framework (LangGraph) | `agent.py` -- full StateGraph with conditional routing |
| Integrate agents with tools/APIs | `tools.py` -- three tools, one read-only calculation, one retrieval, one write |
| RAG pipeline with source references | `retrieval.py` -- every result carries its source doc id/title |
| Least-privilege tool access + human approval for high-risk actions | `agent.py`'s `execute_tools` -- `submit_declaration` is the only tool routed through `interrupt()`; everything else runs immediately |
| Structured outputs / tool descriptions | Each tool in `tools.py` has a typed signature and docstring LangChain turns into the tool schema the LLM sees |
| Task evaluation sets, tool-call accuracy | `eval.py` -- 5 scored test cases, two metrics |
| Trace agent steps | Every run's full message history (`result["messages"]`) is the trace -- each tool call, its args, and its result are all there in order |
| Memory / context across a conversation | `MemorySaver` checkpointer + `thread_id` -- state persists across turns in `cli.py` |

## What this does NOT cover yet (be honest about this in interviews)

- No real MCP (Model Context Protocol) server/client wiring -- the tools are plain
  LangChain tools, not exposed over MCP. Adding an MCP server in front of `tools.py`
  would be the natural next step if you want to go further.
- No hybrid search (keyword + vector) -- just vector (or TF-IDF fallback), no BM25 layer.
- No prompt-injection defenses specifically tested against.
- No production execution limits/timeouts/retry logic beyond LangGraph's defaults.

Better to know exactly where the edges are than to overclaim in an interview.
