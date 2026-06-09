"""Eval 2 — context stuffing (the baseline we want Pinecone to beat).

Loads ALL 50 state docs into one giant context window and asks Claude the 5
demo queries against the whole pile. This is the "just stuff it in the prompt"
approach: every query pays for the entire corpus, and the model has to track
~50 scattered facts while answering.

    uv run context_stuffing.py

Requires ANTHROPIC_API_KEY in .env.
"""

from __future__ import annotations

from common import (
    MODEL,
    QUERIES,
    ANSWER_SYSTEM,
    ask_states,
    get_anthropic,
    grade,
    load_docs,
    print_scorecard,
    print_usage,
    save_results,
    summarize_usage,
)


def build_corpus(docs) -> str:
    body = "\n\n---\n\n".join(d.text for d in docs)
    return f"{ANSWER_SYSTEM}\n\nCONTEXT — all 50 state documents follow.\n\n{body}"


def main() -> None:
    client = get_anthropic()
    docs = load_docs()
    corpus = build_corpus(docs)
    print(f"Stuffing {len(docs)} docs (~{len(corpus):,} chars) into context per query.\n")

    grades, per_q, usages = [], [], []
    for q in QUERIES:
        print(f"  asking {q.id} ...", flush=True)
        states, usage = ask_states(client, corpus, q.question)
        g = grade(q, states)
        grades.append(g)
        usages.append(usage)
        per_q.append({"qid": q.id, "predicted": states, "f1": g.f1,
                      "correct": g.correct, "usage": usage})

    summary = print_scorecard(f"CONTEXT STUFFING  ({MODEL}, all 50 docs in context)", grades)

    # The corpus is identical across the 5 queries, so the model still READS the
    # full ~75K tokens every query — but prompt caching bills most of it at the
    # cheap cache-read rate after the first call.
    u = summarize_usage(usages)
    print_usage(u, note="(corpus cached across queries → cheap cache-reads)")

    save_results("context_stuffing", {
        "approach": "context_stuffing", "model": MODEL,
        "docs": len(docs), "summary": summary, "usage": u, "queries": per_q,
    })


if __name__ == "__main__":
    main()
