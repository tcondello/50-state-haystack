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
    save_results,
)

# Opus 4.8 pricing, $/1M tokens
PRICE_IN, PRICE_OUT, PRICE_CACHE_READ = 5.0, 25.0, 0.50


def build_corpus(docs) -> str:
    body = "\n\n---\n\n".join(d.text for d in docs)
    return f"{ANSWER_SYSTEM}\n\nCONTEXT — all 50 state documents follow.\n\n{body}"


def main() -> None:
    client = get_anthropic()
    docs = load_docs()
    corpus = build_corpus(docs)
    print(f"Stuffing {len(docs)} docs (~{len(corpus):,} chars) into context per query.\n")

    grades, per_q, totals = [], [], {"input": 0, "cached": 0, "output": 0}
    for q in QUERIES:
        print(f"  asking {q.id} ...", flush=True)
        states, usage = ask_states(client, corpus, q.question)
        g = grade(q, states)
        grades.append(g)
        totals["input"] += usage["input_tokens"]
        totals["cached"] += usage["cache_read_input_tokens"]
        totals["output"] += usage["output_tokens"]
        per_q.append({"qid": q.id, "predicted": states, "f1": g.f1,
                      "correct": g.correct, "usage": usage})

    summary = print_scorecard(f"CONTEXT STUFFING  ({MODEL}, all 50 docs in context)", grades)

    # The system prompt (the corpus) is identical across the 5 queries, so after
    # the first call it's served from cache at ~0.1x. Cost both ways.
    billed_in = totals["input"]
    cached = totals["cached"]
    cost = (billed_in * PRICE_IN + cached * PRICE_CACHE_READ + totals["output"] * PRICE_OUT) / 1e6
    print(f"\n  Tokens over 5 queries:  input(billed) {billed_in:,} | "
          f"cache-read {cached:,} | output {totals['output']:,}")
    print(f"  Est. cost (5 queries):  ${cost:.4f}")

    save_results("context_stuffing", {
        "approach": "context_stuffing", "model": MODEL,
        "docs": len(docs), "summary": summary, "totals": totals,
        "est_cost_usd": round(cost, 4), "queries": per_q,
    })


if __name__ == "__main__":
    main()
