"""50-state-haystack — entry point.

Three evals demonstrating retrieval-vs-context-stuffing on a 50-document corpus:

    uv run analyze_dataset.py      # 1. dataset stats (size, words, tokens)
    uv run context_stuffing.py     # 2. stuff all 50 docs in context, ask 5 queries
    uv run pinecone_retrieval.py   # 3. same 5 queries via Pinecone integrated inference

`uv run main.py` runs all three in order. See README.md / HANDOVER.md for detail.
"""

import subprocess
import sys


SCRIPTS = ["analyze_dataset.py", "context_stuffing.py", "pinecone_retrieval.py"]


def main() -> None:
    for script in SCRIPTS:
        print(f"\n{'#' * 64}\n# {script}\n{'#' * 64}")
        rc = subprocess.call([sys.executable, script])
        if rc != 0:
            print(f"\n{script} exited with {rc} (likely a missing API key — see .env.example).")


if __name__ == "__main__":
    main()
