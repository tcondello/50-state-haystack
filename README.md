# 50-state-haystack

> A Pinecone scale demo: 50 state-fact documents with 250 traceable "needle" facts, built to show why vector retrieval beats stuffing 50 docs into a context window.

To answer *"which states have the Northern Cardinal as their state bird?"* by context stuffing, you load all 50 documents (~37K tokens) and trust the model to track 50 scattered facts. Pinecone answers it in one query with a metadata filter — and the gap widens as the question requires more cross-document synthesis.

See [`HANDOVER.md`](./HANDOVER.md) for the full dataset design, ingestion strategy, and the 5 demo queries.

## Setup

**Requirements:** Python 3.12+, [uv](https://docs.astral.sh/uv/)

```bash
# Clone the repo
git clone <repo-url>
cd 50-state-haystack

# Install dependencies
uv sync

# Configure environment
cp .env.example .env
# Edit .env and add your PINECONE_API_KEY
```

## Usage

```bash
uv run main.py
```

## The Dataset

- `state-data/` — 50 final narrative markdown docs (one per state, 725–832 words)
- `ANSWER_KEY.md` — verified answers to the 5 demo queries
- `HANDOVER.md` — full data model, metadata schema, and ingestion guide

## Development

```bash
# Add a dependency
uv add <package>

# Run with a specific Python version
uv run --python 3.12 main.py
```
