# 50-state-haystack

Pinecone scale demo: a 50-document state-facts retrieval dataset (250 traceable "needle" facts) that demonstrates why vector retrieval beats context-window stuffing as cross-document synthesis grows.

## Stack

- Python 3.12
- [uv](https://docs.astral.sh/uv/) — package and project manager
- [python-dotenv](https://github.com/theskumar/python-dotenv) — loads `.env` into environment
- [pinecone](https://docs.pinecone.io/) — vector database; uses **integrated inference** (server-side embedding with `multilingual-e5-large`)
- [anthropic](https://docs.claude.com/) — Claude (`claude-opus-4-8`) answers the demo queries in both tests

## Evals

| Script | What it does | Keys |
|--------|--------------|------|
| `analyze_dataset.py` | Dataset stats; Claude `count_tokens` for accurate token counts (not tiktoken) | optional ANTHROPIC |
| `context_stuffing.py` | All 50 docs in one context window; 5 queries; graded | ANTHROPIC |
| `pinecone_retrieval.py` | Chunk → integrated-inference index → retrieve top-K → 5 queries; graded | PINECONE + ANTHROPIC |
| `common.py` | Shared: doc loading, chunking, the 5 queries + ground truth, `ask_states`, grader | — |

Grading is deterministic: queries force a `{"states":[...]}` structured output, scored
(P/R/F1 + exact-order for ranked queries) against `ANSWER_KEY.md`. Same model in both
tests — only the context differs. Results land in `results/*.json` (gitignored).

## Environment Setup

Secrets and configuration live in `.env` (gitignored). The `.env.example` file
documents all required variables. To get started:

```bash
cp .env.example .env
# Fill in your values in .env
```

Load env vars in Python:

```python
from dotenv import load_dotenv
import os

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
```

## Project Structure

```
50-state-haystack/
  main.py          # Entry point
  state-data/      # 50 final state-fact narrative docs (one per state)
  ANSWER_KEY.md    # Verified answers to the 5 demo queries
  HANDOVER.md      # Full dataset design + ingestion guide (read this first)
  .env             # Secrets (gitignored)
  .env.example     # Committed secrets template
  pyproject.toml   # Project metadata and dependencies
  uv.lock          # Locked dependency versions
  CLAUDE.md        # This file
  README.md        # User-facing documentation
```

## What This Is

A corpus of 50 ~750-word state narratives, each embedding 5 precisely placed
"needle facts" (capital, admission_date, capital_vs_largest_city, state_bird,
highest_point). The 5 demo queries each require synthesizing one needle type
across all 50 documents — the kind of task that breaks context stuffing but is
trivial with metadata-filtered vector retrieval. See `HANDOVER.md` for the full
data model, chunking strategy, metadata schema, and demo queries.

## Development Commands

```bash
uv sync             # Install / sync dependencies
uv run main.py      # Run the project
uv add <package>    # Add a dependency
uv remove <package> # Remove a dependency
```

## Conventions

- Always run Python via `uv run`, never `python3` directly.
- Chunk final docs by `##` section headers — never mid-paragraph (needle facts
  live inside paragraphs; splitting them defeats the demo).
- Any bulk job (ingestion, scraping) must be resumable and emit live progress.
