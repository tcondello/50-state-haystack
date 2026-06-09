"""Shared helpers for the 50-state-haystack evals.

Loads the dataset, defines the 5 demo queries + verified ground truth (from
ANSWER_KEY.md), and provides the Claude answer + grading machinery used by both
the context-stuffing and the Pinecone retrieval tests so the two are scored
identically (apples-to-apples).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
STATE_DATA = ROOT / "state-data"
RESULTS_DIR = ROOT / "results"

# The Claude model used to answer the demo queries in BOTH tests. Keeping it
# fixed is what makes the comparison fair: same brain, different context.
MODEL = "claude-opus-4-8"

HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
SECTION_SPLIT = re.compile(r"\n##\s+")
FACT_ID = re.compile(r"<!--\s*([a-z]{2}_\d+)\s*-->")


# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #
@dataclass
class StateDoc:
    slug: str          # e.g. "new_hampshire"
    name: str          # e.g. "New Hampshire" (from the H1)
    raw: str           # full markdown, comments intact
    text: str          # markdown with HTML fact-id comments stripped
    path: Path


def _clean(md: str) -> str:
    """Strip the invisible <!-- xx_001 --> fact-id markers; collapse the
    blank lines they leave behind."""
    out = HTML_COMMENT.sub("", md)
    return re.sub(r"[ \t]+\n", "\n", out).strip()


def load_docs() -> list[StateDoc]:
    paths = sorted(STATE_DATA.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No state docs found in {STATE_DATA}")
    docs = []
    for p in paths:
        raw = p.read_text(encoding="utf-8")
        # Derive the name from the filename slug — robust for all 50 states.
        # (Some docs have a malformed H1 with the intro sentence appended, so
        # parsing the H1 line is unreliable.)
        name = " ".join(w.capitalize() for w in p.stem.split("_"))
        docs.append(StateDoc(slug=p.stem, name=name, raw=raw, text=_clean(raw), path=p))
    return docs


@dataclass
class Chunk:
    id: str
    state: str
    section: str
    text: str
    fact_ids: list[str] = field(default_factory=list)


def chunk_doc(doc: StateDoc) -> list[Chunk]:
    """Split a state doc on its `##` section headers (the natural boundaries
    per HANDOVER.md). The intro before the first `##` becomes the 'Overview'
    chunk. Fact-id comments are recorded as metadata, then stripped from the
    embedded/displayed text."""
    parts = SECTION_SPLIT.split(doc.raw)
    chunks: list[Chunk] = []

    intro = parts[0]
    sections = [("Overview", intro)] + [
        (p.splitlines()[0].strip(), p) for p in parts[1:]
    ]
    for i, (title, body) in enumerate(sections):
        clean = _clean(body)
        if not clean:
            continue
        chunks.append(
            Chunk(
                id=f"{doc.slug}-{i}",
                state=doc.name,
                section=title,
                text=clean,
                fact_ids=FACT_ID.findall(body),
            )
        )
    return chunks


# --------------------------------------------------------------------------- #
# The 5 demo queries + verified ground truth (from ANSWER_KEY.md)
# --------------------------------------------------------------------------- #
@dataclass
class Query:
    id: str
    question: str
    kind: str            # "set" (order-independent) | "ranked" (order matters)
    expected: list[str]  # ground-truth states (ordered for "ranked")
    section: str         # the doc section whose chunk carries this needle —
                         # used by the metadata-filter retrieval mode


QUERIES: list[Query] = [
    Query(
        id="Q1",
        question="Which states entered the union before 1800? List every such state.",
        kind="set",
        expected=[
            "Delaware", "Pennsylvania", "New Jersey", "Georgia", "Connecticut",
            "Massachusetts", "Maryland", "South Carolina", "New Hampshire",
            "Virginia", "New York", "North Carolina", "Rhode Island", "Vermont",
            "Kentucky", "Tennessee",
        ],
        section="Overview",   # admission date lives in the intro
    ),
    Query(
        id="Q2",
        question="List all states where the capital is NOT the largest city.",
        kind="set",
        expected=[
            "Alabama", "Alaska", "California", "Connecticut", "Delaware",
            "Florida", "Illinois", "Kansas", "Kentucky", "Louisiana", "Maine",
            "Maryland", "Michigan", "Minnesota", "Missouri", "Montana",
            "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico",
            "New York", "North Carolina", "North Dakota", "Oregon",
            "Pennsylvania", "South Dakota", "Texas", "Vermont", "Virginia",
            "Washington", "Wisconsin",
        ],
        section="Overview",   # capital vs. largest city lives in the intro
    ),
    Query(
        id="Q3",
        question="Which states have the Northern Cardinal as their state bird? List every such state.",
        kind="set",
        expected=[
            "Illinois", "Indiana", "Kentucky", "North Carolina", "Ohio",
            "Virginia", "West Virginia",
        ],
        section="State Symbols",   # state bird lives here
    ),
    Query(
        id="Q4",
        question=(
            "Which 5 states have the LOWEST highest points (the lowest maximum "
            "elevation)? List exactly 5 states, ordered from lowest to highest."
        ),
        kind="ranked",
        expected=["Florida", "Delaware", "Louisiana", "Mississippi", "Rhode Island"],
        section="Geography",   # highest point lives here
    ),
    Query(
        id="Q5",
        question=(
            "Rank the last 10 states admitted to the union, from the 41st state "
            "admitted through the 50th. List exactly 10 states in admission order."
        ),
        kind="ranked",
        expected=[
            "Montana", "Washington", "Idaho", "Wyoming", "Utah", "Oklahoma",
            "New Mexico", "Arizona", "Alaska", "Hawaii",
        ],
        section="Overview",   # admission order/date lives in the intro
    ),
]

# Structured-output schema both tests force the model into — eliminates answer
# parsing ambiguity so grading is deterministic.
STATES_SCHEMA = {
    "type": "object",
    "properties": {
        "states": {
            "type": "array",
            "items": {"type": "string"},
            "description": "The states answering the question; ordered when the question asks for a ranking.",
        }
    },
    "required": ["states"],
    "additionalProperties": False,
}

ALL_STATES = {d.name for d in load_docs()} if STATE_DATA.exists() else set()


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


# --------------------------------------------------------------------------- #
# Grading
# --------------------------------------------------------------------------- #
@dataclass
class Grade:
    qid: str
    kind: str
    precision: float
    recall: float
    f1: float
    correct: bool        # exact set match, or exact ordered match for "ranked"
    predicted: list[str]
    missing: list[str]
    extra: list[str]
    order_correct: bool | None = None

    def summary(self) -> str:
        mark = "PASS" if self.correct else "FAIL"
        line = (
            f"  {self.qid}  [{mark}]  P={self.precision:.2f} R={self.recall:.2f} "
            f"F1={self.f1:.2f}  (got {len(self.predicted)}, truth {len(self.predicted) - len(self.extra) + len(self.missing)})"
        )
        if self.missing:
            line += f"\n        missing: {', '.join(self.missing)}"
        if self.extra:
            line += f"\n        extra:   {', '.join(self.extra)}"
        return line


def grade(q: Query, predicted: list[str]) -> Grade:
    pred = [_norm(s) for s in predicted]
    truth = [_norm(s) for s in q.expected]
    pred_set, truth_set = set(pred), set(truth)
    tp = len(pred_set & truth_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(truth_set) if truth_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # map normalized -> original-cased expected for readable diffs
    truth_disp = {_norm(s): s for s in q.expected}
    pred_disp = {_norm(s): s for s in predicted}
    missing = [truth_disp[s] for s in truth if s not in pred_set]
    extra = [pred_disp.get(s, s) for s in pred if s not in truth_set]

    order_correct = None
    if q.kind == "ranked":
        order_correct = pred == truth
        correct = order_correct
    else:
        correct = pred_set == truth_set

    return Grade(
        qid=q.id, kind=q.kind, precision=precision, recall=recall, f1=f1,
        correct=correct, predicted=predicted, missing=missing, extra=extra,
        order_correct=order_correct,
    )


# --------------------------------------------------------------------------- #
# Claude
# --------------------------------------------------------------------------- #
ANSWER_SYSTEM = (
    "You answer questions about U.S. states using ONLY the provided context. "
    "Do not use outside knowledge. Return the list of states that answer the "
    "question. If the question asks for a ranking or 'lowest/last N', return "
    "the states in the required order. Use the state's common name (e.g. "
    "'New York', 'West Virginia')."
)


def get_anthropic():
    import anthropic

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set. Add it to .env (see .env.example)."
        )
    return anthropic.Anthropic()


def ask_states(client, context: str, question: str, cache: bool = True) -> tuple[list[str], dict]:
    """Ask Claude the question against `context`, forcing a {"states":[...]}
    JSON answer. Streams (so large thinking + answer never hits an HTTP
    timeout). Returns (states, usage) where usage is a token-count dict.

    `cache=True` marks the context for prompt caching — correct when the SAME
    context is reused across queries (context stuffing). Set `cache=False` when
    the context is unique per query (retrieved passages), where caching would
    only add a wasted cache-write charge with no read to amortize it.
    """
    sys_block = {"type": "text", "text": context}
    if cache:
        sys_block["cache_control"] = {"type": "ephemeral"}
    with client.messages.stream(
        model=MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        output_config={
            "effort": "high",
            "format": {"type": "json_schema", "schema": STATES_SCHEMA},
        },
        system=[sys_block],
        messages=[{"role": "user", "content": question}],
    ) as stream:
        msg = stream.get_final_message()

    text = next((b.text for b in msg.content if b.type == "text"), None)
    if text is None:
        raise RuntimeError(f"No text block in response (stop={msg.stop_reason})")
    u = msg.usage
    usage = {
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
    }
    return json.loads(text)["states"], usage


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
# Opus 4.8 pricing, $/1M tokens
PRICE_IN, PRICE_OUT, PRICE_CACHE_READ, PRICE_CACHE_WRITE = 5.0, 25.0, 0.50, 6.25


def summarize_usage(usages: list[dict]) -> dict:
    """Aggregate per-query usage into honest totals.

    `input_tokens` from the API is only the UNCACHED remainder — the bulk of a
    cached/cache-written prompt lives in cache_read / cache_creation. The fair
    'how much context did the model read' metric is the sum of all three.
    Billed cost applies the per-tier multipliers.
    """
    inp = sum(u["input_tokens"] for u in usages)
    read = sum(u["cache_read_input_tokens"] for u in usages)
    write = sum(u["cache_creation_input_tokens"] for u in usages)
    out = sum(u["output_tokens"] for u in usages)
    prompt_total = inp + read + write
    cost = (inp * PRICE_IN + read * PRICE_CACHE_READ + write * PRICE_CACHE_WRITE
            + out * PRICE_OUT) / 1e6
    n = len(usages) or 1
    return {
        "queries": len(usages),
        "input_tokens": inp, "cache_read": read, "cache_creation": write,
        "output_tokens": out, "prompt_tokens_total": prompt_total,
        "prompt_tokens_per_query": round(prompt_total / n),
        "billed_cost_usd": round(cost, 4),
    }


def print_usage(u: dict, note: str = "") -> None:
    n = u["queries"]
    print(f"\n  Context read by the model: {u['prompt_tokens_total']:,} tokens over "
          f"{n} queries  (~{u['prompt_tokens_per_query']:,}/query)")
    print(f"    breakdown: uncached {u['input_tokens']:,} | cache-read {u['cache_read']:,} "
          f"| cache-write {u['cache_creation']:,} | output {u['output_tokens']:,}")
    print(f"  Billed cost ({n} queries):   ${u['billed_cost_usd']:.4f}" + (f"   {note}" if note else ""))


def print_scorecard(title: str, grades: list[Grade]) -> dict:
    print(f"\n{'=' * 64}\n{title}\n{'=' * 64}")
    for g in grades:
        print(g.summary())
    n = len(grades)
    passed = sum(g.correct for g in grades)
    macro_f1 = sum(g.f1 for g in grades) / n if n else 0.0
    print(f"\n  Exact-correct: {passed}/{n}    Macro-F1: {macro_f1:.3f}")
    return {"passed": passed, "total": n, "macro_f1": macro_f1}


def save_results(name: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{name}.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out.relative_to(ROOT)}")
    return out
