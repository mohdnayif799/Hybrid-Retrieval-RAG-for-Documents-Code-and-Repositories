"""
The second holdout (holdout2.yaml): 44 questions written after v4 closed,
because v4 Phase 6 used up the first one.

AI-written, not human validated: questions, gold spans and labels come from an
AI. Never tune on it. It is scored once, by
benchmark/v3/generation/final_v5.py, which needs --final-look.

    python -m benchmark.v3.holdout2 --verify [--archive PATH]

``verify`` recomputes the SHA-256 of the question file and of gold.py (the
span rules are part of what a label means) and refuses if either changed.
There is no re-freeze: a changed set is a new holdout with a new name.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

V3_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(V3_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.v3 import dataset as D
from benchmark.v3 import freeze as F

QUERIES_PATH = os.path.join(V3_DIR, "holdout2.yaml")
MANIFEST_PATH = os.path.join(V3_DIR, "holdout2_manifest.json")
FROZEN_FILES = ("benchmark/v3/holdout2.yaml", "benchmark/v3/gold.py")


def verify(manifest_path: str = MANIFEST_PATH, root: str = PROJECT_ROOT) -> dict:
    """The manifest, or freeze.FrozenFileChanged if a frozen file changed."""
    return F.verify(manifest_path, root)


def load() -> list:
    """The questions, after checking the freeze."""
    verify()
    return D.load(QUERIES_PATH)["queries"]


def n_parts(query: dict) -> int:
    """How many different pieces of information the question needs."""
    parts = set()
    for i, entry in enumerate(query.get("gold") or []):
        part = entry.get("part", f"p{i}")
        parts.update(part if isinstance(part, list) else [part])
    return len(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true", required=True)
    parser.add_argument("--archive", help="also resolve every gold span against the corpus")
    args = parser.parse_args()
    manifest = verify()
    print(f"holdout2 intact: {manifest['n_queries']} questions, "
          f"manifest {manifest['manifest_sha256'][:12]}")
    if args.archive:
        from benchmark.v3 import gold as G
        from benchmark.v3.corpus import load_corpus

        chunks, parents, _ = load_corpus(args.archive)
        data = D.load(QUERIES_PATH)
        _, errors, _ = D.validate(data, chunks, parents, G.NearDuplicates(chunks))
        for e in errors:
            print("ERROR", e)
        print("gold spans resolve" if not errors else f"{len(errors)} error(s)")
        return 1 if errors else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
