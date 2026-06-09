"""Eval 1 — dataset statistics.

Quick data-science pass over the 50 state docs: per-file word count, byte size,
section count, needle-fact count, and (when ANTHROPIC_API_KEY is set) accurate
Claude token counts per file and for the full concatenated corpus. The corpus
token total is the headline number: it's what context-stuffing costs you on
every single query.

    uv run analyze_dataset.py            # local stats (+ tokens if key present)
    uv run analyze_dataset.py --no-tokens

Token counts use Claude's /count_tokens endpoint, NOT tiktoken — tiktoken is
OpenAI's tokenizer and undercounts Claude tokens by 15-20%.
"""

from __future__ import annotations

import os
import statistics
import sys

from common import FACT_ID, MODEL, SECTION_SPLIT, load_docs, save_results


def count_tokens_fn():
    """Return a fn(text)->int using Claude's count_tokens, or None if no key."""
    if "--no-tokens" in sys.argv or not os.getenv("ANTHROPIC_API_KEY"):
        return None
    import anthropic

    client = anthropic.Anthropic()

    def _count(text: str) -> int:
        return client.messages.count_tokens(
            model=MODEL, messages=[{"role": "user", "content": text}]
        ).input_tokens

    return _count


def main() -> None:
    docs = load_docs()
    count = count_tokens_fn()

    rows = []
    for d in docs:
        words = len(d.text.split())
        sections = len(SECTION_SPLIT.split(d.raw))
        needles = len(FACT_ID.findall(d.raw))
        tokens = count(d.text) if count else None
        rows.append(
            {
                "state": d.name,
                "words": words,
                "bytes": len(d.raw.encode("utf-8")),
                "sections": sections,
                "fact_ids": needles,
                "tokens": tokens,
            }
        )

    words = [r["words"] for r in rows]
    total_bytes = sum(r["bytes"] for r in rows)

    # full corpus token count = the single concatenated blob you'd stuff
    corpus = "\n\n---\n\n".join(d.text for d in docs)
    corpus_tokens = count(corpus) if count else None

    # ----- table -----
    tok_hdr = "Tokens" if count else "Tokens*"
    print(f"\n{'State':<18}{'Words':>7}{'Bytes':>8}{'Sect':>6}{'Facts':>7}{tok_hdr:>9}")
    print("-" * 55)
    for r in sorted(rows, key=lambda r: r["state"]):
        tok = r["tokens"] if r["tokens"] is not None else "—"
        print(
            f"{r['state']:<18}{r['words']:>7}{r['bytes']:>8}{r['sections']:>6}"
            f"{r['fact_ids']:>7}{str(tok):>9}"
        )

    # ----- summary -----
    print(f"\n{'=' * 55}\nDATASET SUMMARY\n{'=' * 55}")
    print(f"  Documents:          {len(docs)}")
    print(f"  Total words:        {sum(words):,}")
    print(f"  Avg words/doc:      {statistics.mean(words):.0f}  "
          f"(min {min(words)}, max {max(words)}, median {statistics.median(words):.0f})")
    print(f"  Total size on disk: {total_bytes / 1024:.1f} KiB")
    print(f"  Needle facts (ids): {sum(r['fact_ids'] for r in rows):,}")

    if count:
        toks = [r["tokens"] for r in rows]
        print(f"\n  Claude tokens/doc:  avg {statistics.mean(toks):.0f}  "
              f"(min {min(toks)}, max {max(toks)})")
        print(f"  Sum of per-doc:     {sum(toks):,} tokens")
        print(f"  Full corpus stuffed:{corpus_tokens:>9,} tokens  <-- cost of EVERY context-stuffed query")
        # input-only cost at Opus 4.8 pricing ($5 / 1M input tokens)
        in_cost = corpus_tokens * 5 / 1_000_000
        print(f"  Stuffed input cost: ${in_cost:.4f} / query (input tokens only, Opus 4.8 @ $5/1M)")
    else:
        approx = sum(len(d.text) for d in docs) // 4
        print(f"\n  * No ANTHROPIC_API_KEY set — token columns omitted.")
        print(f"    Rough estimate (chars/4): ~{approx:,} tokens total. Set the key "
              f"for accurate Claude counts.")

    save_results(
        "dataset_stats",
        {
            "model": MODEL,
            "documents": len(docs),
            "total_words": sum(words),
            "avg_words": round(statistics.mean(words), 1),
            "total_bytes": total_bytes,
            "total_fact_ids": sum(r["fact_ids"] for r in rows),
            "corpus_tokens": corpus_tokens,
            "per_doc": rows,
        },
    )


if __name__ == "__main__":
    main()
