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

## Evals

Three scripts, run in this order. All grading is deterministic: each query forces
Claude into a `{"states": [...]}` JSON answer, then scores it (precision/recall/F1,
plus exact-order for the ranked queries) against the verified ground truth in
`ANSWER_KEY.md`. The same Claude model (`claude-opus-4-8`) answers in both tests —
only the *context* differs.

```bash
uv run analyze_dataset.py      # 1. size, words, and accurate Claude token counts
uv run context_stuffing.py     # 2. all 50 docs in one context window, 5 queries  [needs ANTHROPIC_API_KEY]
uv run pinecone_retrieval.py   # 3. same 5 queries via Pinecone integrated inference [needs both keys]
uv run main.py                 # runs all three in order
```

- **`analyze_dataset.py`** — local stats always; if `ANTHROPIC_API_KEY` is set, also
  reports per-doc and full-corpus token counts via Claude's `count_tokens` (not
  tiktoken). The corpus token total is what context-stuffing costs on every query.
- **`context_stuffing.py`** — the baseline. Stuffs the whole corpus into a cached
  system prompt and asks all 5 queries against it. Reports accuracy + token cost.
- **`pinecone_retrieval.py`** — chunks each doc by `##` section (~300 chunks),
  upserts into a Pinecone index with **integrated inference** (`multilingual-e5-large`
  embeds server-side), then answers each query from the retrieved passages.
  Ingestion is resumable (idempotent upserts, skips if already populated) and shows
  live progress. Flags: `--top-k`, `--filter-by-section`, `--reingest`, `--index`.
  - default is **semantic top-K** retrieval.
  - `--filter-by-section` is the HANDOVER's intended approach: metadata-filter each
    query to the one section that carries its needle (capital/admission → Overview,
    state bird → State Symbols, elevation → Geography), retrieving ~1 chunk per
    state. (Section stands in for the source YAML's `needle_type`, which isn't in
    this repo.)

Results are written to `results/*.json` (gitignored).

### Findings (Opus 4.8, 50 docs / ~75K corpus tokens)

| Approach | Accuracy | Tokens read / query | Billed (5 queries) |
|----------|:--------:|--------------------:|-------------------:|
| Context stuffing (all 50 docs) | **5/5** (F1 1.00) | ~75,088 | $0.26¹ |
| Pinecone semantic, `top_k=55` | 3/5 (F1 0.96) | ~13,837 | $0.38 |
| Pinecone semantic, `top_k=150` | 4/5 (F1 1.00) | ~38,222 | $0.98 |
| Pinecone section-filtered (`top_k=50`) | **5/5** (F1 1.00) | ~12,761 | $0.37 |

¹ cheapest in $ only because the corpus fits *and* prompt-caching amortizes it across
the 5 queries (cache-reads at $0.5/1M); retrieved contexts are unique per query so
they can't be cached.

**Takeaways.** At 50 docs, context stuffing is perfectly accurate — a frontier model
with a 1M window handles 75K tokens fine, so the "stuffing breaks" claim needs a much
larger corpus or a weaker model to show. The retrieval win here is about **tokens read
per query**: section-filtered retrieval matches stuffing's accuracy while reading ~6×
fewer tokens — and that gap grows linearly with corpus size (stuffing re-reads
*everything* every query; filtered retrieval reads ~1 chunk/state regardless). Naive
semantic top-K is recall-bound on the global "scan every state" queries (Q1/Q2) unless
you raise `top_k` (more tokens) — which is exactly why the metadata filter matters.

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
