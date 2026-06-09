"""Eval 3 — Pinecone retrieval with integrated inference.

Same 5 demo queries, same Claude model, same structured-output grading as
context_stuffing.py — but instead of stuffing all 50 docs into the prompt, we:

  1. chunk each doc by `##` section (~6 chunks/state, ~300 total),
  2. upsert into a Pinecone index with INTEGRATED INFERENCE (Pinecone embeds the
     text for us with multilingual-e5-large — no embedding code on our side),
  3. for each query, semantically search the index and feed only the top-K
     retrieved chunks to Claude.

Ingestion is resumable (idempotent upserts; skips if the index is already
populated) and observable (live per-batch progress).

    uv run pinecone_retrieval.py                 # ingest if needed, then query
    uv run pinecone_retrieval.py --reingest       # force re-ingest
    uv run pinecone_retrieval.py --top-k 80       # widen retrieval

Requires PINECONE_API_KEY and ANTHROPIC_API_KEY in .env.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from common import (
    MODEL,
    QUERIES,
    ANSWER_SYSTEM,
    ask_states,
    chunk_doc,
    get_anthropic,
    grade,
    load_docs,
    print_scorecard,
    print_usage,
    save_results,
    summarize_usage,
)

NAMESPACE = "states"
EMBED_MODEL = "multilingual-e5-large"
TEXT_FIELD = "chunk_text"          # the field Pinecone embeds (the fieldMap)
UPSERT_BATCH = 50


def get_pinecone():
    from pinecone import Pinecone

    if not os.getenv("PINECONE_API_KEY"):
        raise SystemExit("PINECONE_API_KEY is not set. Add it to .env (see .env.example).")
    return Pinecone(api_key=os.environ["PINECONE_API_KEY"])


def ensure_index(pc, name: str):
    if pc.has_index(name):
        return pc.Index(name=name)
    print(f"Creating integrated index '{name}' (model={EMBED_MODEL}) ...", flush=True)
    pc.create_index_for_model(
        name=name,
        cloud="aws",
        region="us-east-1",
        embed={"model": EMBED_MODEL, "field_map": {"text": TEXT_FIELD}},
    )
    # wait until ready
    for _ in range(60):
        desc = pc.describe_index(name)
        ready = getattr(desc.status, "ready", None)
        if ready is None and isinstance(desc.status, dict):
            ready = desc.status.get("ready")
        if ready:
            break
        time.sleep(2)
    print("  index ready.")
    return pc.Index(name=name)


def vector_count(index) -> int:
    try:
        return index.describe_index_stats().total_vector_count or 0
    except Exception:
        return 0


def ingest(index, chunks, reingest: bool) -> None:
    existing = vector_count(index)
    if existing >= len(chunks) and not reingest:
        print(f"Index already has {existing} vectors (>= {len(chunks)} chunks) — "
              f"skipping ingest. Use --reingest to force.\n")
        return

    print(f"Upserting {len(chunks)} chunks in batches of {UPSERT_BATCH} ...", flush=True)
    t0 = time.monotonic()
    for start in range(0, len(chunks), UPSERT_BATCH):
        batch = chunks[start:start + UPSERT_BATCH]
        records = [
            {
                "_id": c.id,
                TEXT_FIELD: c.text,
                "state": c.state,
                "section": c.section,
                "fact_ids": c.fact_ids or ["none"],
            }
            for c in batch
        ]
        index.upsert_records(records=records, namespace=NAMESPACE)
        done = min(start + UPSERT_BATCH, len(chunks))
        elapsed = time.monotonic() - t0
        print(f"  {done:>3}/{len(chunks)} upserted  ({done / len(chunks) * 100:4.0f}%, "
              f"{elapsed:4.1f}s)", flush=True)

    # integrated upsert -> embedding is async; wait until searchable
    print("  waiting for vectors to become searchable ...", flush=True)
    for _ in range(60):
        if vector_count(index) >= len(chunks):
            break
        time.sleep(2)
    print(f"  done — {vector_count(index)} vectors indexed.\n")


def _hit_fields(hit) -> dict:
    try:
        return hit["fields"]
    except (TypeError, KeyError):
        return getattr(hit, "fields", {})


def retrieve(index, question: str, top_k: int, section: str | None = None) -> list[dict]:
    # When `section` is given, filter to the one section that carries this
    # needle (e.g. state bird -> "State Symbols"), so we retrieve ~1 chunk per
    # state instead of hoping top-K covers all 50. This is the HANDOVER's
    # metadata-filter thesis, using section as the (reliable) stand-in for the
    # source YAML's needle_type.
    kwargs = {"namespace": NAMESPACE, "top_k": top_k, "inputs": {"text": question}}
    if section:
        kwargs["filter"] = {"section": {"$eq": section}}
    res = index.search(**kwargs)
    hits = res.result.hits
    out = []
    for h in hits:
        f = _hit_fields(h)
        out.append({"state": f.get("state", "?"), "section": f.get("section", "?"),
                    "text": f.get(TEXT_FIELD, "")})
    return out


def build_context(hits: list[dict]) -> str:
    blocks = [f"## {h['state']} — {h['section']}\n{h['text']}" for h in hits]
    body = "\n\n".join(blocks)
    return f"{ANSWER_SYSTEM}\n\nCONTEXT — retrieved passages follow.\n\n{body}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=55,
                    help="passages to retrieve per query (default 55; >50 so "
                         "aggregate questions can pull ~1 chunk per state)")
    ap.add_argument("--filter-by-section", action="store_true",
                    help="metadata-filter each query to the section carrying its "
                         "needle (1 chunk per state) — the HANDOVER's intended approach")
    ap.add_argument("--reingest", action="store_true")
    ap.add_argument("--index", default=os.getenv("PINECONE_INDEX", "state-facts-haystack"))
    args = ap.parse_args()

    pc = get_pinecone()
    client = get_anthropic()

    docs = load_docs()
    chunks = [c for d in docs for c in chunk_doc(d)]
    print(f"{len(docs)} docs -> {len(chunks)} chunks "
          f"({len(chunks) / len(docs):.1f} per state).\n")

    index = ensure_index(pc, args.index)
    ingest(index, chunks, args.reingest)

    mode = "section-filtered" if args.filter_by_section else "semantic top-k"
    print(f"Retrieval mode: {mode}\n")

    grades, per_q, usages = [], [], []
    for q in QUERIES:
        section = q.section if args.filter_by_section else None
        hits = retrieve(index, q.question, args.top_k, section=section)
        states_retrieved = len({h["state"] for h in hits})
        print(f"  {q.id}: retrieved {len(hits)} passages across {states_retrieved} states ...",
              flush=True)
        # cache=False: each query's retrieved context is unique, so caching
        # would only add a wasted cache-write with nothing to read it back.
        states, usage = ask_states(client, build_context(hits), q.question, cache=False)
        g = grade(q, states)
        grades.append(g)
        usages.append(usage)
        per_q.append({"qid": q.id, "predicted": states, "f1": g.f1, "correct": g.correct,
                      "retrieved_passages": len(hits), "states_covered": states_retrieved,
                      "usage": usage})

    summary = print_scorecard(
        f"PINECONE RETRIEVAL  ({MODEL}, integrated {EMBED_MODEL}, top_k={args.top_k})", grades)

    u = summarize_usage(usages)
    print_usage(u, note=f"(only top-{args.top_k} passages per query — vs stuffing's full corpus)")

    save_results("pinecone_retrieval", {
        "approach": "pinecone_retrieval", "model": MODEL, "embed_model": EMBED_MODEL,
        "index": args.index, "top_k": args.top_k, "chunks": len(chunks),
        "summary": summary, "usage": u, "queries": per_q,
    })


if __name__ == "__main__":
    main()
