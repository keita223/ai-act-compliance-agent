# AI Act Compliance Agent

A multi-agent system that helps analyze whether an AI system complies with the EU AI Act ([Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)).

> **Disclaimer:** This tool helps analyze compliance with the EU AI Act. It does not replace legal advice.

## Status

🚧 **Work in progress.** The data pipeline, the evaluated retrieval layer, the MCP server, the LangGraph multi-agent pipeline and its [evaluation](#evaluation) are done; the API, demo UI and deployment are next. See the [roadmap](#roadmap).

## What it will do

From the description of an AI system, the agent will:

1. **Classify its risk level** under the AI Act: prohibited practice, high risk, limited risk (transparency obligations) or minimal risk.
2. **Retrieve the applicable articles and annexes** from the official text (retrieval-augmented generation).
3. **Identify compliance gaps.**
4. **Write a report with an action plan**, where every claim is linked to a real article of the regulation.

## Planned architecture

| Component | Role |
|---|---|
| RAG over the official AI Act text | Find the relevant articles and annexes |
| MCP server | Expose the tools (article search, classification, etc.) |
| LangGraph agents | Classifier, legal researcher, auditor and writer |
| Citation guardrail | Reject any article that does not exist in the official text |
| Evaluation | Classification accuracy, citation reliability, retrieval quality |
| Production | FastAPI, demo UI, Docker, CI/CD, Google Cloud Run, Langfuse |

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) and Git.

```bash
git clone https://github.com/keita223/ai-act-compliance-agent.git
cd ai-act-compliance-agent

# Create the virtual environment and install the exact locked dependencies
uv sync

# Install the Git hook that runs the checks before each commit
uv run pre-commit install

# Create your local settings file (never commit .env)
cp .env.example .env
```

## Development

```bash
uv run pytest                    # run the tests
uv run ruff check .              # lint
uv run ruff format .             # format
uv run pre-commit run --all-files  # run every pre-commit check
```

## Project structure

```
ai-act-compliance-agent/
├── data/
│   ├── raw/            # official EUR-Lex HTML + manifest (URL, SHA-256, date)
│   ├── processed/      # articles, annexes, chunks (JSON) and FAISS index
│   └── eval/           # annotated retrieval questions, pipeline cases and results
├── docs/               # evaluation report
├── src/ai_act_agent/   # application package
├── tests/              # pytest tests
├── .env.example        # template for local secrets
├── .pre-commit-config.yaml
├── pyproject.toml      # project metadata, dependencies, tool settings
└── uv.lock             # exact dependency versions
```

## Data source

The AI Act text comes from [EUR-Lex](https://eur-lex.europa.eu/), © European Union.

- **Main text:** the consolidated version of 27 July 2026, which includes the amendments of Regulation (EU) 2026/1744. EUR-Lex states that consolidated versions are a documentation tool with no legal effect; only the texts published in the Official Journal are authentic.
- **Also kept:** the original text published in the Official Journal in 2024, for future version comparisons.

```bash
uv run python -m ai_act_agent.download  # download the raw HTML into data/raw/
uv run python -m ai_act_agent.parse     # write articles and annexes to data/processed/
```

The parsed data contains 119 articles (with numbered paragraphs) and 14 annexes (with numbered points).

## Retrieval

- **Chunks:** one chunk per article paragraph or annex point (734 chunks), with a citable reference such as `Article 6(2)` or `Annex III, point 4`. Long texts are split between sentences (max 250 words).
- **Embeddings:** [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (local, MIT license), so a question in French finds the English text.
- **Index:** exact FAISS inner-product search (`IndexFlatIP`) on normalized vectors.

```bash
uv run python -m ai_act_agent.chunking        # write data/processed/ai_act_chunks.json
uv run python -m ai_act_agent.search          # build the FAISS index
uv run python -m ai_act_agent.eval_retrieval  # run the retrieval evaluation
```

### Retrieval evaluation

28 hand-checked questions (14 French, 14 English) describe AI systems in everyday words, e.g. *"software that sorts job applicants' CVs"*. Each one lists the expected article or annex point, with the sentence of the regulation that justifies it ([questions](data/eval/retrieval_questions.json)). A result counts as correct at article level (`Article 5(1)` matches `Article 5`).

| Chunking | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| **By legal structure** (paragraph / annex point) | 734 | **0.57** | **0.75** | **0.79** | **0.65** |
| Fixed size (200 words, 50-word overlap) | 386 | 0.46 | 0.54 | 0.71 | 0.54 |

Both methods use the same text and the same model; only the chunking differs. Fixed-size windows that span two articles count as a hit for both, which favours the baseline.

**Limits:** 28 questions is a small sample (one question = 3.6 points), and the questions were written before the results were seen and not changed afterwards. French questions score lower than English ones (Hit@5 0.64 vs 0.93), and misses are mostly vocabulary gaps (a "chatbot" is, in the regulation, an "AI system intended to interact directly with natural persons").

## MCP server

The search is exposed as an [MCP](https://modelcontextprotocol.io) server (official Python SDK v2), so any MCP host (Claude Desktop, Claude Code, IDEs, our future agents) can use it.

| Tool | Role |
|---|---|
| `search_ai_act(query, k)` | **Find**: the k passages closest to a description in plain words (English or French), each with a citable reference such as `Annex III, point 4` |
| `get_article(reference)` | **Check**: the exact text of `Article 6`, `Article 6(2)`, `Annex III` or `Annex III, point 4`, or an error if the reference does not exist (never "the closest one"). Base of the citation guardrail |

```bash
uv run mcp dev src/ai_act_agent/mcp_server.py               # try the tools in the MCP Inspector
uv run python -m ai_act_agent.mcp_server                     # stdio (default)
uv run python -m ai_act_agent.mcp_server --transport streamable-http
```

### Use it in Claude Desktop

Add the server to `claude_desktop_config.json` (Settings > Developer > Edit Config), then restart Claude Desktop. Use absolute paths (on Windows, double the backslashes):

```json
{
  "mcpServers": {
    "ai-act": {
      "command": "/absolute/path/to/uv",
      "args": ["run", "--project", "/absolute/path/to/ai-act-compliance-agent", "python", "-m", "ai_act_agent.mcp_server"]
    }
  }
}
```

The server loads the embedding model at startup (about 20 seconds), then answers each call in well under a second.

## Agent pipeline

Four nodes in a [LangGraph](https://docs.langchain.com/oss/python/langgraph/graph-api) graph. Out-of-scope or unclear systems skip research and audit:

```
START -> classify --(in scope)--> research -> audit -> write -> END
                  \--(out of scope / needs more information)--> write
```

| Node | What the LLM does | What the code guarantees |
|---|---|---|
| Classifier | Fills a checklist (Art. 2, 5, 6, Annex I, Annex III, Art. 50) with quotes | Decides the risk level with fixed rules |
| Researcher | Rewrites the description into legal search queries | Fixed base obligations per level and role; search results fused with Reciprocal Rank Fusion |
| Auditor | Decides, per provision, if it applies and if it is met | "Met" or "gap" only with a quote really present in the user's text, otherwise "unknown" |
| Writer | Writes a short summary and one action per gap | Verdicts, references, quotes, counts and disclaimer are written by code; actions on references outside the audit are dropped |

LLM calls use free tiers with fallback (Gemini, then Groq, then OpenRouter) through their OpenAI-compatible endpoints. Copy `.env.example` to `.env` and set at least one key and model. Then:

```bash
uv run python -m ai_act_agent.pipeline "Our HR software ranks job applicants' CVs." --role deployer --measures "Recruiters review every shortlist."
```

It prints the Markdown report and the LLM usage per node (calls, tokens, latency). A full audit takes about 30 to 50 seconds on free tiers.

## HTTP API

A [FastAPI](https://fastapi.tiangolo.com/) app exposes the pipeline. The embedding model and the index are loaded once at startup (about 15 seconds):

```bash
uv run fastapi dev src/ai_act_agent/api.py
```

Interactive docs: http://127.0.0.1:8000/docs.

| Route | What it does |
|---|---|
| `GET /health` | Returns `{"status": "ok"}` (no LLM call) |
| `POST /audit` | Body `{"description": ..., "role": "deployer", "measures": ...}`. Returns the structured report, the same report as Markdown, the LLM usage per node and the disclaimer |

Invalid input returns 422. If every LLM provider fails, the API returns 503 with a generic message; the details go to the server logs only.

The public demo is protected by limits, set in `.env` (see `.env.example`):

- 3 audits per IP per hour;
- 100 audits per day;
- 2 audits at a time.

A refused request gets 429 (limit reached) or 503 (busy), with a `Retry-After` header. Invalid requests use no quota, and `/health` is never limited. The counters live in memory, so they are meant for a single instance and reset when it restarts. With several instances, a shared store such as Redis would be needed.

## Evaluation

28 annotated cases (8 dev, 20 held-out test), model pinned to `gemini-3.5-flash-lite`, 3 full runs of the same code. Full method, per-run tables and known errors: [docs/EVALUATION.md](docs/EVALUATION.md).

| Test split (20 cases, 3 runs) | Result |
|---|---|
| Risk level accuracy | **95%** mean (90% / 100% / 95%) |
| Risky systems rated as less risky | **0** / 60 |
| Cited references that do not exist in the Act | **0** / 3,929 |
| Gap reported as met (false reassurance) | **0** |
| Latency per audit (LLM time) | p50 22.5 s, p95 54.6 s |
| Estimated cost per audit (paid-tier price, 2027-01-01) | ≈ $0.02 (actual: $0, free tier) |

One change to the classifier's JSON schema, asking for the reasoning before the answer, raised test accuracy from 80% to 90% in a before/after comparison with pre-registered criteria.

## Roadmap

- [x] Project setup: uv, `src` layout, pytest, ruff, pre-commit, secrets handling
- [x] AI Act data: download the official text and split it by article and annex
- [x] Retrieval: embeddings, vector index, search evaluation
- [x] MCP server exposing the tools
- [x] LangGraph multi-agent pipeline
- [x] Evaluation on annotated cases and citation guardrail
- [ ] API, demo UI, Docker, CI/CD and Cloud Run deployment
