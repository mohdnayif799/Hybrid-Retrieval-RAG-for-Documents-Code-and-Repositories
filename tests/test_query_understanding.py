"""
Typo correction and intent (src/query_understanding.py, v4 Phase 3).

The corrector must fix misspellings of the chat's own corpus words and leave
everything else alone: corpus words, English words and their inflections,
code-like words, short words and anything ambiguous. It must be fast. Intent
comes from fixed wording rules.
"""

import random
import statistics
import time

import pytest
from langchain_core.documents import Document

from src.hybrid_retrieval import BM25Index, HybridRetriever, format_retrieval_log
from src.query_understanding import (
    TypoCorrector,
    damerau_levenshtein,
    detect_intent,
    english_words,
    is_english,
)

CORPUS_WORDS = ["exception", "exceptions", "redirect", "redirects", "timeout", "request",
                "requests", "authentication", "verification", "certificate", "environment",
                "proxy", "proxies", "session", "written", "adapter", "adapters"]


def corrector(extra=()):
    return TypoCorrector.from_tokens([CORPUS_WORDS + list(extra)] * 2)


# ── correction ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("typed, fixed", [
    ("how do i set a timout on a reqest", "how do i set a timeout on a request"),
    ("turn off ssl certifcate verfication", "turn off ssl certificate verification"),
    ("digest authentcation", "digest authentication"),
    ("Exeption handling", "Exception handling"),           # capitalisation kept
])
def test_misspellings_of_corpus_words_are_corrected(typed, fixed):
    assert corrector().correct(typed)[0] == fixed


@pytest.mark.parametrize("query", [
    "standalone rewritten question",      # English, not in the corpus: protected by morphology
    "how does the session handle redirects",
    "resolve_redirect",                   # snake_case identifier
    "PreparedRequest exeption",           # CamelCase skipped; only the plain word may change
    "HTTPS ADAPTR",                       # all caps
    "requests.exeption",                  # dotted name
    "call timout() now",                  # call syntax
    "the `timout` value",                 # backticks
    "retry3 timout4",                     # next to digits
    "the wrod",                           # short words are never touched
])
def test_code_like_english_and_short_words_are_left_alone(query):
    fixed, n = corrector().correct(query)
    if query == "PreparedRequest exeption":
        assert fixed == "PreparedRequest exception" and n == 1
    else:
        assert (fixed, n) == (query, 0)


def test_the_first_letter_is_never_changed():
    c = corrector(extra=["certificate"])
    assert c.suggest("sertificate") is None
    assert c.suggest("certifcate") == "certificate"


def test_ambiguous_candidates_are_left_alone():
    c = TypoCorrector.from_tokens([["parse", "parsed"], ["parse", "parsed"]],
                                  protected=frozenset())
    # "parsd" is one edit from both, and neither is 3x more frequent.
    assert c.suggest("parsd") is None
    frequent = TypoCorrector.from_tokens([["parse"]] * 9 + [["parsed"]], protected=frozenset())
    assert frequent.suggest("parsd") == "parse"


def test_distance_limits_depend_on_word_length():
    c = TypoCorrector.from_tokens([["timeout", "authentication"]] * 2, protected=frozenset())
    assert c.suggest("tmout") is None                 # 7 letters: one edit only
    assert c.suggest("authentcaton") == "authentication"   # 14 letters: two edits allowed


def test_damerau_levenshtein_counts_a_transposition_as_one_edit():
    assert damerau_levenshtein("exampel", "example", 2) == 1
    assert damerau_levenshtein("abc", "xyz", 1) == 2      # capped at limit + 1


def test_english_list_and_morphology():
    words = english_words()
    assert len(words) > 20_000 and "exception" in words
    assert is_english("rewritten", words) and is_english("enabling", words)
    assert not is_english("timout", words)


# ── intent ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("question, intent", [
    ("Summarise the onboarding notes", "summary"),
    ("What is this repository about?", "summary"),
    ("List all the steps for writing a report", "list"),
    ("Which kinds of charts are covered?", "list"),
    ("What are the reasons a report gets written?", "list"),
    ("How does the retry behaviour work?", "explain"),
    ("Why is the moon receding?", "explain"),
    ("What is the default timeout?", "fact"),
    ("CaseInsensitiveDict", "fact"),
])
def test_intent_rules(question, intent):
    assert detect_intent(question) == intent


# ── in the retriever ─────────────────────────────────────────────────────────

class StubVectorRetriever:
    def __init__(self, docs):
        self.docs, self.calls = docs, []

    def invoke(self, query):
        self.calls.append(query)
        return self.docs


def _corpus():
    return [Document(page_content=f"The {w} setting controls the client.", metadata={"source": "a.txt"})
            for w in CORPUS_WORDS]


def test_the_retriever_corrects_the_query_it_searches_with(capsys):
    docs = _corpus()
    stub = StubVectorRetriever(docs)
    HybridRetriever(vector_retriever=stub, bm25_index=BM25Index(docs)).invoke("set a timout")
    assert stub.calls == ["set a timeout"]
    err = capsys.readouterr().err
    assert "typo_fixes=1" in err and "intent=fact" in err
    assert "timout" not in err and "timeout" not in err      # no query text in logs


def test_correction_can_be_turned_off_and_needs_bm25():
    docs = _corpus()
    off = StubVectorRetriever(docs)
    HybridRetriever(vector_retriever=off, bm25_index=BM25Index(docs),
                    correct_typos=False).invoke("set a timout")
    no_bm25 = StubVectorRetriever(docs)
    HybridRetriever(vector_retriever=no_bm25, bm25_index=None).invoke("set a timout")
    assert off.calls == ["set a timout"] and no_bm25.calls == ["set a timout"]


def test_the_corrector_is_built_once_per_bm25_index():
    docs = _corpus()
    index = BM25Index(docs)
    r = HybridRetriever(vector_retriever=StubVectorRetriever(docs), bm25_index=index)
    r.correct_query("timout")
    first = index.typo_corrector
    HybridRetriever(vector_retriever=StubVectorRetriever(docs), bm25_index=index).correct_query("x")
    assert index.typo_corrector is first


def test_the_log_line_carries_only_counts_and_labels():
    line = format_retrieval_log(10, 10, 5, 1.0, "none", True, typo_fixes=2, intent="list")
    assert line.endswith("typo_fixes=2 intent=list")
    assert format_retrieval_log(1, 0, None, None, "none", True, intent="free text").endswith(
        "intent=-")


def test_the_compact_index_finds_exactly_what_brute_force_finds():
    """Hashed delete keys must not lose or invent a correction."""
    rng = random.Random(11)
    words = sorted(w for w in english_words() if len(w) >= 4)
    vocab = rng.sample(words, 3000)
    tokens = [[rng.choice(vocab) for _ in range(50)] for _ in range(200)]
    fast = TypoCorrector.from_tokens(tokens, protected=frozenset())
    brute = TypoCorrector.from_tokens(tokens, protected=frozenset())
    everything = {w for w in brute.frequency if len(w) >= 4}
    brute._candidates = lambda word, limit: everything
    probes = []
    for w in rng.sample(vocab, 400):
        i = rng.randrange(1, len(w))
        probes += [w[:i] + w[i + 1:], w[:i] + w[i] + w[i:], w[:i] + "x" + w[i + 1:]]
        if len(w) >= 8:
            probes.append(w[:i] + w[i + 1:i + 2] + w[i + 3:])        # two edits
    assert sum(brute.suggest(p) is not None for p in probes) > 300
    assert [fast.suggest(p) for p in probes] == [brute.suggest(p) for p in probes]
    assert fast.index_size() > 0 and fast.index_bytes() == 12 * fast.index_size()


# ── speed (pre-registered: p95 under 20 ms on a 1,000-chunk store) ──────────

def test_correction_is_fast_on_a_thousand_chunk_store():
    rng = random.Random(7)
    words = sorted(english_words())
    chunks = [[rng.choice(words) for _ in range(120)] for _ in range(1000)]
    c = TypoCorrector.from_tokens(chunks)
    queries = []
    for i in range(200):
        w = rng.choice(words)
        if len(w) >= 6:
            w = w[:2] + w[3:]                           # drop a letter
        queries.append(f"how does the {w} option work for request number {i}")
    times = []
    for q in queries:
        t = time.perf_counter()
        c.correct(q)
        times.append(1000 * (time.perf_counter() - t))
    p95 = statistics.quantiles(times, n=20)[18]
    assert p95 < 20.0, f"p95 {p95:.2f} ms"


# ── multi-part trigger (v4 Phase 5b, pre-registered) ─────────────────────────

from src.query_understanding import is_multi_part, split_parts  # noqa: E402


@pytest.mark.parametrize("question, expected", [
    ("Which exception is raised, and where is that ceiling actually set?", True),
    ("How does digest login react to a 401, and how does it hook into the response?", True),
    ("When a redirect turns my request into a GET, which codes cause that, and is the body kept?", True),
    ("What is X? Where is it set?", True),                          # two question marks
    ("If proxies come from both my environment and the call itself, which one wins?", False),
    ("List the headers and cookies a session sends", False),        # noun-phrase "and"
    ("What is the default timeout?", False),
    ("Explain sessions and adapters", False),
])
def test_the_multi_part_trigger(question, expected):
    assert is_multi_part(question) is expected


def test_split_parts_at_the_clause_and():
    assert split_parts("Which exception is raised, and where is that ceiling set?") == [
        "Which exception is raised", "where is that ceiling set?"]
    assert split_parts("What is X? Where is it set?") == ["What is X?", "Where is it set?"]
    assert split_parts("What is the default timeout?") == ["What is the default timeout?"]
