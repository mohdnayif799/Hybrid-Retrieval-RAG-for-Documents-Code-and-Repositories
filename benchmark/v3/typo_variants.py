"""
The synthetic typo set: one seeded misspelling per dev question.

    python -m benchmark.v3.typo_variants --write     # once, before any corrector exists
    python -m benchmark.v3.typo_variants --verify    # what the evaluation runs first

Why: the dev split has only 7 real misspelled questions, too few to measure
a typo corrector. This set misspells one content word in each answerable dev
question that has one, so the corrector can be measured on about a hundred
typos. Each variant keeps its source question's gold.

Rules, fixed before the corrector was written:
* Source questions: answerable DEV questions only, excluding the qtype
  "misspelled" (they are already misspelled). Holdout is never read.
* Eligible words: letters only, 5 or more, not a stopword, not an identifier
  (no inner capitals, not all caps). Questions without one are skipped.
* One word per question and one edit per word, chosen by a random generator
  seeded with (SEED, question id), so the set does not depend on file order:
  swap two adjacent letters, drop a letter, double a letter, or replace a
  letter with a neighbouring key on a QWERTY keyboard. The first letter is
  never edited.
* Typos that happen to form real words are KEPT. A corrector cannot fix
  them, and dropping them would flatter it. The evaluation reports real-word
  and non-word typos separately.

Caveat recorded with the results: every variant is a single edit, which is
exactly the kind of error an edit-distance corrector is built for, so this
set flatters such a corrector. The 7 real misspelled questions are the
honest test.

Frozen: --write records the SHA-256 of typo_set.json and of this file in
typo_freeze.json. --verify refuses if either changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys

V3_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(V3_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SET_PATH = os.path.join(V3_DIR, "typo_set.json")
FREEZE_PATH = os.path.join(V3_DIR, "typo_freeze.json")
SEED = 20261128
MIN_WORD = 5
EDITS = ("swap", "delete", "double", "substitute")

STOPWORDS = frozenset(["about", "above", "after", "again", "against", "because", "before", "being", "below", "between", "could", "doing", "during", "every", "from", "have", "having", "into", "itself", "might", "other", "ought", "ourselves", "should", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "under", "until", "very", "what", "when", "where", "which", "while", "whom", "whose", "with", "would", "your", "yours", "does", "done", "also", "than", "that", "just", "only", "some", "such", "each", "many", "much", "more", "most"])

# Neighbouring keys on a QWERTY keyboard (lower case).
QWERTY = {
    "q": "wa", "w": "qeas", "e": "wrsd", "r": "etdf", "t": "ryfg", "y": "tugh", "u": "yihj",
    "i": "uojk", "o": "ipkl", "p": "ol", "a": "qwsz", "s": "awedxz", "d": "serfcx",
    "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "j": "huikmn", "k": "jiolm", "l": "kop",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}

WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\S")


def eligible(word: str) -> bool:
    if not word.isalpha() or len(word) < MIN_WORD:
        return False
    if word.lower() in STOPWORDS:
        return False
    if word.isupper() or any(c.isupper() for c in word[1:]):
        return False                     # acronyms and CamelCase identifiers
    return True


def misspell(word: str, rng: random.Random) -> tuple[str, str]:
    """One edit, never on the first letter; returns (typo, edit name)."""
    for _ in range(20):
        edit = rng.choice(EDITS)
        i = rng.randrange(1, len(word))
        if edit == "swap":
            if i >= len(word) - 1 or word[i] == word[i + 1]:
                continue
            typo = word[:i] + word[i + 1] + word[i] + word[i + 2:]
        elif edit == "delete":
            typo = word[:i] + word[i + 1:]
        elif edit == "double":
            typo = word[:i] + word[i] + word[i:]
        else:
            choices = QWERTY.get(word[i].lower())
            if not choices:
                continue
            c = rng.choice(choices)
            typo = word[:i] + (c.upper() if word[i].isupper() else c) + word[i + 1:]
        if typo != word:
            return typo, edit
    raise RuntimeError(f"could not misspell {word!r}")


def variant(qid: str, question: str) -> dict | None:
    """The typo variant of one question, or None when it has no eligible word."""
    rng = random.Random(f"{SEED}:{qid}")
    spans = [(m.start(), m.end()) for m in re.finditer(r"[A-Za-z]+", question)]
    candidates = [(s, e) for s, e in spans if eligible(question[s:e])]
    if not candidates:
        return None
    s, e = rng.choice(candidates)
    typo, edit = misspell(question[s:e], rng)
    return {"id": f"typo:{qid}", "source_id": qid, "question": question[:s] + typo + question[e:],
            "edit": edit, "word_start": s, "word_len": e - s}


def build() -> dict:
    from benchmark.v3 import dataset as D
    from benchmark.v3 import freeze

    splits = freeze.load_split_assignments()
    items, skipped = [], []
    for q in sorted(D.load()["queries"], key=lambda q: q["id"]):
        if splits.get(q["id"]) != "dev" or q["qtype"] in ("unanswerable", "misspelled"):
            continue
        v = variant(q["id"], q["question"])
        if v is None:
            skipped.append(q["id"])
        else:
            v["qtype"] = q["qtype"]
            items.append(v)
    return {"seed": SEED, "rules": "see benchmark/v3/typo_variants.py",
            "n": len(items), "skipped_no_eligible_word": skipped, "items": items}


def _sha(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read().replace(b"\r\n", b"\n")).hexdigest()


def write() -> dict:
    data = build()
    with open(SET_PATH, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    freeze = {"typo_set.json": _sha(SET_PATH), "typo_variants.py": _sha(__file__)}
    with open(FREEZE_PATH, "w", encoding="utf-8") as handle:
        json.dump(freeze, handle, indent=1)
        handle.write("\n")
    return data


def verify() -> dict:
    """The frozen set, or SystemExit if it or its generator changed."""
    with open(FREEZE_PATH, encoding="utf-8") as handle:
        frozen = json.load(handle)
    for name, path in (("typo_set.json", SET_PATH), ("typo_variants.py", __file__)):
        if _sha(path) != frozen[name]:
            raise SystemExit(f"refusing: {name} changed since the typo set was frozen")
    with open(SET_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    data = write() if args.write else verify()
    edits = {}
    for item in data["items"]:
        edits[item["edit"]] = edits.get(item["edit"], 0) + 1
    print(f"typo set: {data['n']} variants ({edits}); "
          f"{len(data['skipped_no_eligible_word'])} dev questions without an eligible word")
    return 0


if __name__ == "__main__":
    sys.exit(main())
