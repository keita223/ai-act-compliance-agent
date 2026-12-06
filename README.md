# AI Act Compliance Agent

A multi-agent system that helps analyze whether an AI system complies with the EU AI Act ([Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)).

> **Disclaimer:** This tool helps analyze compliance with the EU AI Act. It does not replace legal advice.

## Status

🚧 **Work in progress.** The project setup is done; the AI Act data pipeline is next. See the [roadmap](#roadmap).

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
├── src/ai_act_agent/   # application package
├── tests/              # pytest tests
├── .env.example        # template for local secrets
├── .pre-commit-config.yaml
├── pyproject.toml      # project metadata, dependencies, tool settings
└── uv.lock             # exact dependency versions
```

## Roadmap

- [x] Project setup: uv, `src` layout, pytest, ruff, pre-commit, secrets handling
- [ ] AI Act data: download the official text and split it by article and annex
- [ ] Retrieval: embeddings, vector index, search evaluation
- [ ] MCP server exposing the tools
- [ ] LangGraph multi-agent pipeline
- [ ] Evaluation on annotated cases and citation guardrail
- [ ] API, demo UI, Docker, CI/CD and Cloud Run deployment
