"""
Query understanding before retrieval: typo correction and intent.

Typo correction (v4 Phase 3, docs/DECISIONS.md). A query word is corrected to
the nearest word of the chat's OWN corpus vocabulary, so a misspelling of a
term that occurs in the user's documents matches it in BM25 and the reranker.
It is deliberately conservative. A word is never touched if it:
* already occurs in the chat's corpus;
* is a common English word (src/data/english_words.txt);
* has fewer than MIN_WORD letters;
* looks like code: an identifier (underscore, inner capitals, all caps), a
  dotted or called name, a word next to a digit, or anything in backticks;
* contains a non-letter.

Two further safeguards against "correcting" a correctly spelled word that the
English list lacks (an existing unit test caught "rewritten" -> "written"
before anything was measured):
* a word is also protected if removing a common prefix or suffix leaves an
  English word (rewritten -> written, enabling -> enable);
* a correction never changes the first letter. First-letter typos are rare,
  and this is a standard spell-checker heuristic. (The synthetic typo set
  never edits first letters either, so this rule cannot make that set look
  better; it can only block wrong corrections.)

Candidates come from a SymSpell-style delete index over the corpus
vocabulary: words within Damerau-Levenshtein distance 1 for 4-7 letters, 2
for 8+. The nearest wins, then the more frequent. The correction is made only
if the winner is unique at that distance or at least AMBIGUITY_RATIO times
more frequent than the runner-up; otherwise the word is left alone.

Only the retrieval query is corrected. The answer prompt keeps the user's own
words. Nothing here logs or returns text beyond the corrected query itself.

Intent (fact / list / explain / summary) comes from ordered rules on the
question's wording, exactly the patterns listed in docs/ROADMAP_v4.md
(Phase 3) before any labels existed. Phases 4 and 5 use it; in Phase 3 it is
only computed and logged as a label.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

MIN_WORD = 4
MAX_DISTANCE_SHORT = 1          # 4-7 letters
MAX_DISTANCE_LONG = 2           # 8+ letters
LONG_WORD = 8
AMBIGUITY_RATIO = 3.0

_ENGLISH_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                             "english_words.txt")
_WORD = re.compile(r"[A-Za-z]+")
_CODE_NEIGHBOURS = set("_./()[]{}<>=:`#$@\\")


@lru_cache(maxsize=1)
def english_words() -> frozenset[str]:
    try:
        with open(_ENGLISH_PATH, encoding="utf-8") as handle:
            return frozenset(line.strip() for line in handle
                             if line.strip() and not line.startswith("#"))
    except OSError:
        return frozenset()


def damerau_levenshtein(a: str, b: str, limit: int) -> int:
    """Optimal string alignment distance, returning limit + 1 once it exceeds limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2: list[int] | None = None
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        best = i
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
            best = min(best, cur[j])
        if best > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


def _deletes(word: str, depth: int) -> set[str]:
    out, frontier = set(), {word}
    for _ in range(depth):
        nxt = set()
        for w in frontier:
            for i in range(len(w)):
                nxt.add(w[:i] + w[i + 1:])
        out |= nxt
        frontier = nxt
    return out


PREFIXES = ("re", "un", "pre", "non", "dis", "mis", "over", "under", "sub", "super", "inter",
            "multi", "auto", "co", "de", "in", "im")
SUFFIXES = ("ing", "ed", "es", "s", "er", "ers", "est", "ly", "ness", "ment", "ments", "able",
            "ible", "ation", "ations", "ion", "ions", "ity", "ive", "al", "ful", "less", "ise",
            "ize", "ised", "ized", "ises", "izes", "d", "en", "n")


def is_english(word: str, words: frozenset) -> bool:
    """In the list, or a common prefix/suffix away from a word in it."""
    if word in words:
        return True
    for p in PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 3 and word[len(p):] in words:
            return True
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            stem = word[: -len(suf)]
            if stem in words or stem + "e" in words or (
                    len(stem) > 3 and stem[-1] == stem[-2] and stem[:-1] in words):
                return True
    return False


def max_distance(word: str) -> int:
    return MAX_DISTANCE_LONG if len(word) >= LONG_WORD else MAX_DISTANCE_SHORT


@dataclass
class TypoCorrector:
    """Built once per chat store from its corpus tokens; cheap to query."""

    frequency: Counter
    protected: frozenset = field(default_factory=frozenset)
    # The delete index, compactly: the hash of every delete key, sorted, with
    # the id of the vocabulary word it came from. A dict of strings took about
    # 30 MB for the 1,222-chunk v3 store; these two arrays take a few MB. A
    # hash collision can only add a candidate, and every candidate is verified
    # with Damerau-Levenshtein, so the corrections are exactly the same.
    _words: list = field(default_factory=list, repr=False)
    _keys: Any = field(default=None, repr=False)
    _ids: Any = field(default=None, repr=False)

    @classmethod
    def from_tokens(cls, token_lists: Iterable[Iterable[str]],
                    protected: frozenset | None = None) -> TypoCorrector:
        freq: Counter = Counter()
        for tokens in token_lists:
            freq.update(t for t in tokens if t.isalpha())
        corrector = cls(frequency=freq,
                        protected=english_words() if protected is None else protected)
        corrector._build()
        return corrector

    def _build(self) -> None:
        words = [w for w in self.frequency if len(w) >= MIN_WORD]
        hashes: list[int] = []
        ids: list[int] = []
        for i, word in enumerate(words):
            for key in {word} | _deletes(word, max_distance(word)):
                hashes.append(hash(key))
                ids.append(i)
        keys = np.fromiter(hashes, dtype=np.int64, count=len(hashes))
        order = np.argsort(keys, kind="stable")
        self._words = words
        self._keys = keys[order]
        self._ids = np.fromiter(ids, dtype=np.int32, count=len(ids))[order]

    def __len__(self) -> int:
        return len(self.frequency)

    def index_size(self) -> int:
        """Number of delete keys in the index."""
        return 0 if self._keys is None else int(self._keys.shape[0])

    def index_bytes(self) -> int:
        """Bytes held by the two index arrays (the word list is shared with frequency)."""
        return 0 if self._keys is None else int(self._keys.nbytes + self._ids.nbytes)

    def _candidates(self, word: str, limit: int) -> set[str]:
        if self._keys is None or not self._keys.shape[0]:
            return set()
        probe = np.fromiter((hash(k) for k in {word} | _deletes(word, limit)), dtype=np.int64)
        lo = np.searchsorted(self._keys, probe, side="left")
        hi = np.searchsorted(self._keys, probe, side="right")
        out: set[str] = set()
        for a, b in zip(lo.tolist(), hi.tolist()):
            if b > a:
                out.update(self._words[i] for i in self._ids[a:b].tolist())
        return out

    def suggest(self, word: str) -> str | None:
        """The correction for one lowercase word, or None to leave it alone."""
        if len(word) < MIN_WORD or word in self.frequency or is_english(word, self.protected):
            return None
        limit = max_distance(word)
        candidates = self._candidates(word, limit)
        scored = []
        for cand in candidates:
            if cand[0] != word[0]:
                continue                                  # never change the first letter
            d = damerau_levenshtein(word, cand, limit)
            if d <= limit:
                scored.append((d, -self.frequency[cand], cand))
        if not scored:
            return None
        scored.sort()
        best_d, best_f, best = scored[0]
        rivals = [s for s in scored[1:] if s[0] == best_d]
        if rivals and -best_f < AMBIGUITY_RATIO * -rivals[0][1]:
            return None                                   # ambiguous: leave it
        return best

    def correct(self, query: str) -> tuple[str, int]:
        """(corrected query, number of words corrected). Code-like words are skipped."""
        out, last, fixes = [], 0, 0
        for m in _WORD.finditer(query):
            word, start, end = m.group(), m.start(), m.end()
            before = query[start - 1] if start > 0 else " "
            after = query[end] if end < len(query) else " "
            code_like = (before in _CODE_NEIGHBOURS or after in _CODE_NEIGHBOURS
                         or before.isdigit() or after.isdigit()
                         or word.isupper() and len(word) > 1
                         or any(c.isupper() for c in word[1:])
                         or _inside_backticks(query, start))
            if code_like:
                continue
            fix = self.suggest(word.lower())
            if fix is None:
                continue
            if word[0].isupper():
                fix = fix[0].upper() + fix[1:]
            out.append(query[last:start])
            out.append(fix)
            last = end
            fixes += 1
        if not fixes:
            return query, 0
        out.append(query[last:])
        return "".join(out), fixes


def _inside_backticks(text: str, pos: int) -> bool:
    return text.count("`", 0, pos) % 2 == 1


# ── intent ───────────────────────────────────────────────────────────────────
# Ordered rules: the first class with a matching pattern wins; otherwise fact.
# These are the patterns docs/ROADMAP_v4.md listed in Phase 0, with simple
# inflections (summarise/summarize, explains, described, compared, ...).

INTENTS = ("fact", "list", "explain", "summary")

_INTENT_RULES: tuple[tuple[str, tuple[re.Pattern, ...]], ...] = tuple(
    (name, tuple(re.compile(p, re.IGNORECASE) for p in patterns)) for name, patterns in (
        ("summary", (
            r"\bsummar(?:y|ies|ise|ised|ize|ized)\b",
            r"\boverview\b",
            r"\bwhat is (?:this|the) (?:document|doc|repo|repository|project|file|paper|library)"
            r" about\b",
            r"\b(?:key|main) points\b",
            r"\btl;?dr\b",
        )),
        ("list", (
            r"\blist\b",
            r"\bwhat are (?:all )?the\b",
            r"\bname all\b",
            r"\benumerate\b",
            r"\bwhich\b.*\bare\b",
            r"\b(?:types|kinds) of\b",
            r"\bhow many\b.*\bwhich\b",
        )),
        ("explain", (
            r"\bhow does\b",
            r"\bwhy\b",
            r"\bexplain\w*",
            r"\bdescrib\w*",
            r"\bwhat happens when\b",
            r"\bdifference between\b",
            r"\bcompar\w*",
        )),
    ))


def detect_intent(question: str) -> str:
    """fact | list | explain | summary, from the question's wording alone."""
    for name, patterns in _INTENT_RULES:
        if any(p.search(question) for p in patterns):
            return name
    return "fact"


# ── multi-part questions (v4 Phase 5b) ───────────────────────────────────────
# Pre-registered in docs/DECISIONS.md (v4 Phase 5b) before this code existed:
# the word right after an " and " (optionally after a comma) starts a new
# clause, or the question has two or more question marks. An "and" inside a
# noun phrase ("both my environment and the call itself") does not fire.

CLAUSE_STARTERS = ("where", "what", "which", "how", "why", "when", "who", "whether",
                   "is", "are", "was", "were", "does", "do", "did", "can", "could",
                   "should", "will", "would")
_SECOND_CLAUSE = re.compile(r",?\s+and\s+(?=(?:" + "|".join(CLAUSE_STARTERS) + r")\b)",
                            re.IGNORECASE)


def is_multi_part(question: str) -> bool:
    """True if the question asks two things (see the rule above)."""
    return question.count("?") >= 2 or bool(_SECOND_CLAUSE.search(question.lower()))


def split_parts(question: str) -> list[str]:
    """
    The parts of a multi-part question, split at each clause-starting "and"
    (and after a "?" that is followed by more text). A question that is not
    multi-part comes back whole, as a one-item list.
    """
    pieces = [p for p in re.split(r"(?<=\?)\s+(?=\S)", question.strip()) if p]
    parts: list[str] = []
    for piece in pieces:
        parts.extend(p.strip(" ,") for p in _SECOND_CLAUSE.split(piece) if p.strip(" ,"))
    return parts or [question]
