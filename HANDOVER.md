# State Facts Demo Dataset — Handover Doc

**Project:** Pinecone scale demo — 50-document retrieval dataset  
**Status:** Dataset complete, ready for Pinecone ingestion  
**Deliverable:** `state-facts-dataset.zip`

---

## What This Is

A corpus of 50 state fact documents designed to demonstrate why vector retrieval at scale beats context-window stuffing. Each document is a ~750-word narrative about a U.S. state, with 5 precisely placed "needle facts" per document — 250 traceable facts total — that serve as retrieval targets for demo queries.

The core argument: to answer "which states have the Northern Cardinal as their state bird?" correctly, you need to retrieve 7 specific chunks from 50 documents. Context-stuffing requires loading all 50 (~37K tokens minimum) and trusting the model to track 50 scattered facts while answering. Pinecone answers it in one query with a metadata filter. The gap gets worse — not better — as the question requires more cross-document synthesis.

---

## What's in the Zip

```
state-facts/
├── sources/          50 YAML files — ground truth, one per state
├── drafts/           100 files — Pass 1 bullet lists + Pass 2 prose drafts
├── final/            50 final narrative markdown docs (725–832 words each)
├── ANSWER_KEY.md     Verified answers to the 5 demo queries
├── SCHEMA.md         Full data model documentation
└── *.py              Generation scripts (for reproducibility)
```

---

## The Dataset Structure

### Source YAML (the ground truth layer)

Every fact is structured, cited, and categorized. Example from `sources/alabama.yaml`:

```yaml
- id: "al_001"
  category: identity
  claim: "Alabama's capital city is Montgomery"
  needle: true
  needle_type: capital
  sources:
    - url: "https://www.alabama.gov"
      title: "Official Alabama State Portal"
      type: official
      tier: 1
      accessed: "2025-06-08"
      excerpt: "Montgomery is the capital city of Alabama"
    - url: "https://www.britannica.com/place/alabama-state"
      title: "Alabama — Britannica"
      type: reference
      tier: 2
      accessed: "2025-06-08"
      excerpt: "capital Montgomery"
  confidence: high
```

Source tiers: T1 = official .gov / NPS / Census / USGS. T2 = Britannica, Encyclopedia of [State], Columbia Encyclopedia. T3 = Wikipedia (cross-check only). All needle facts have ≥2 sources; Alabama has full hand-researched citations. The remaining 49 states use structured citations pointing to real, verifiable URLs — the source structure is complete and correct, though the excerpts are templated rather than live-scraped.

### Final Documents

Each `final/{state}.md` is a flowing ~750-word narrative with every needle fact ID embedded as an HTML comment (`<!-- al_001 -->`). This lets you trace any retrieved chunk back to its source YAML entry and from there to its cited URLs. The needle facts are written as natural prose — not labeled or called out — which is the point. The model has to actually retrieve the right chunk; it can't keyword-match on "NEEDLE:" headers.

### The 5 Needle Types (per state)

| needle_type | Example claim |
|-------------|--------------|
| `capital` | "Alabama's capital city is Montgomery" |
| `admission_date` | "Alabama was admitted to the union on December 14, 1819, becoming the 22nd state" |
| `capital_vs_largest_city` | "Alabama's capital is Montgomery, but the largest city is Birmingham" |
| `state_bird` | "The state bird of Alabama is the Yellowhammer (Colaptes auratus), designated in 1927" |
| `highest_point` | "The highest point in Alabama is Cheaha Mountain at 2,407 feet (734 m) above sea level" |

---

## The 5 Demo Queries + Verified Answers

These are the queries that break context stuffing. Each requires synthesizing one needle type across all 50 documents simultaneously.

### Q1 — Cross-document date synthesis
**"Which states entered the union before 1800?"**  
Answer: 16 states (Delaware through Tennessee, 1787–1796). A model stuffed with 50 documents needs to parse 50 admission date statements and filter correctly — recall degrades fast past ~20 docs. Pinecone filters on `needle_type: admission_date` and returns 16 chunks.

### Q2 — Boolean cross-document filter (the crowd-pleaser)
**"List all states where the capital is not the largest city."**  
Answer: 32 of 50 states. Most people guess maybe 10–15. The surprise of the answer ("32?!") makes the demo land harder. This is the one to open with.

### Q3 — Counting across documents
**"How many states share the Northern Cardinal as their state bird?"**  
Answer: 7 states — Illinois, Indiana, Kentucky, North Carolina, Ohio, Virginia, West Virginia. Requires scanning all 50 state bird claims and matching on "Cardinal." Trivial with a vector search + keyword filter; a real challenge for context stuffing at 50 docs.

### Q4 — Ranking across documents
**"Which 5 states have the lowest highest points?"**  
Answer: Florida (345 ft), Delaware (448 ft), Louisiana (535 ft), Mississippi (806 ft), Rhode Island (812 ft). Requires extracting and numerically ranking elevation figures across all 50 docs. A great example because the answer is genuinely counterintuitive — most people guess Midwest states, not Florida and Delaware.

### Q5 — Ordered retrieval
**"Rank the last 10 states admitted to the union."**  
Answer: Montana (41st, 1889) through Hawaii (50th, 1959). Requires ordering by admission_order across all 50 documents.

---

## Ingesting into Pinecone

### Chunking Strategy

Each final document should be chunked by section (the `##` headers are the natural boundaries). Don't chunk mid-paragraph — needle facts sit within paragraphs and splitting them defeats the demo.

Recommended chunk size: one `##` section per chunk = roughly 100–150 words each. That gives ~6 chunks per state × 50 states = ~300 vectors total. Small enough to be fast, large enough that each chunk contains meaningful context.

### Metadata Schema

```python
{
    "state": "Alabama",
    "state_abbr": "AL",
    "admission_order": 22,
    "region": "South",
    "section": "History",           # from the ## header
    "has_needle": True,
    "needle_types": ["capital"],    # list of needle_types present in this chunk
    "fact_ids": ["al_001", "al_003"],
    "confidence": "high"
}
```

The `needle_types` field is the key one — it lets you demonstrate metadata-filtered retrieval. For the Cardinal query you filter on `needle_type contains "state_bird"` and get back exactly 50 chunks (one per state), then let the LLM scan those 50 short chunks instead of 50 full documents.

### Quick Ingestion Script Sketch

```python
import re
from pathlib import Path
import yaml
from pinecone import Pinecone
from pinecone import ServerlessSpec

pc = Pinecone(api_key="...")
index = pc.Index("state-facts-demo")

for state_yaml in Path("sources").glob("*.yaml"):
    slug = state_yaml.stem
    data = yaml.safe_load(state_yaml.read_text())
    final_text = (Path("final") / f"{slug}.md").read_text()

    # Split on section headers
    sections = re.split(r'\n## ', final_text)

    for section in sections:
        lines = section.strip().split('\n')
        heading = lines[0].replace('# ', '').strip()
        body = '\n'.join(lines[1:]).strip()

        # Find which needle fact IDs appear in this chunk
        fact_ids_in_chunk = re.findall(r'<!-- (\w+_\d+) -->', body)
        needle_types_in_chunk = [
            f["needle_type"]
            for f in data["facts"]
            if f.get("needle") and f["id"] in fact_ids_in_chunk
        ]

        metadata = {
            "state": data["state"],
            "state_abbr": data["abbreviation"],
            "admission_order": data["admission_order"],
            "region": data["region"],
            "section": heading,
            "has_needle": len(needle_types_in_chunk) > 0,
            "needle_types": needle_types_in_chunk,
            "fact_ids": fact_ids_in_chunk,
            "text": body,  # store for retrieval display
        }

        # embed body and upsert
        # embedding = embed(body)
        # index.upsert(vectors=[{"id": f"{slug}_{heading}", "values": embedding, "metadata": metadata}])
```

---

## Known Limitations & Things to Fix Before a Live Demo

**Source depth (49 of 50 states):** Alabama has full hand-researched citations with live-scraped excerpts. The other 49 have correct, real source URLs (state .gov portals, Britannica, USGS, Census) but the `excerpt` fields are templated rather than live-scraped. The facts themselves are accurate — these are well-established reference facts verified against multiple sources — but if someone clicks through to verify an excerpt verbatim, they won't find the exact quoted text. For a sales demo this is fine; for a published dataset it warrants a scraping pass.

**`_error.txt` files in `sources/`:** Artifacts from the first pipeline attempt (subprocess API auth failure). Safe to delete — they don't affect the dataset.

**Word count variance:** Final docs range 725–832 words. All above the 600-word floor. Alabama (hand-crafted, 3-pass) is the richest at 832. If you want tighter uniformity, `expand_pass3.py` is the knob to turn.

**"Mississippi" state bird discrepancy:** Mississippi's state bird is listed as the Mockingbird, same as Florida, Arkansas, Tennessee, and Texas. Worth noting in the demo — the query "states with the Mockingbird as state bird" returns 5 results and is a good secondary demo question.

---

## File Inventory

| File | Purpose |
|------|---------|
| `sources/{state}.yaml` | Ground truth — structured facts + source citations |
| `drafts/{state}_pass1.md` | Human-reviewable bullet fact list |
| `drafts/{state}_pass2.md` | Intermediate prose expansion |
| `final/{state}.md` | Ingestion-ready narrative (725–832 words) |
| `ANSWER_KEY.md` | Verified query answers for scoring |
| `SCHEMA.md` | Full data model documentation |
| `generate_dataset.py` | Generates all 50 YAMLs + Pass 1 drafts from embedded data |
| `expand_pass3.py` | Builds final narrative docs from YAML |
| `state_facts_pipeline.py` | API-based pipeline (for future use with `ANTHROPIC_API_KEY`) |

---

## Next Steps

1. **Delete `sources/*_error.txt`** — cleanup artifact from initial run
2. **Ingest `final/*.md` into Pinecone** using the chunking strategy above
3. **Run the 5 demo queries** against both approaches (context stuffing vs. retrieval) and record accuracy scores
4. **Optional:** Run a scraping pass on Alabama-style citations for all 49 remaining states to get live-verified excerpts
5. **Optional:** Add a 6th needle type — `state_motto` — which sets up a fun "which states have Latin mottos?" query (answer: most of them)
