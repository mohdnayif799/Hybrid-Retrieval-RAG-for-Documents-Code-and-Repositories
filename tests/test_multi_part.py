"""
v4 Phase 5b: retrieval for multi-part questions (src/hybrid_retrieval.py),
gated by the pre-registered trigger (src/query_understanding.is_multi_part).
"""

import io

from langchain_core.documents import Document

from src.hybrid_retrieval import BM25Index, HybridRetriever, chunk_key


class StubVector:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, query):
        return self.docs


class CountingReranker:
    """Scores a passage by how many of the query's words it contains."""

    def __init__(self):
        self.calls = []

    def score(self, query, passages, budget_s=None):
        self.calls.append((query, len(passages), budget_s))
        words = set(query.lower().replace("?", "").split())
        return [float(len(words & set(p.lower().split()))) for p in passages]


def _docs():
    topics = ["redirect limit exception", "ceiling setting location", "proxy environment",
              "cookie jar", "timeout default", "adapter mount order"]
    return [Document(page_content=f"{topics[i % len(topics)]} chunk {i}",
                     metadata={"source": "a.py", "page": 0, "start_index": i * 100})
            for i in range(60)]


def _retriever(mode, **kw):
    docs = _docs()
    return HybridRetriever(vector_retriever=StubVector(docs), bm25_index=BM25Index(docs),
                           reranker=CountingReranker(), correct_typos=False,
                           multi_part_mode=mode, log_stream=io.StringIO(), **kw)


MULTI = "Which redirect limit exception is raised, and where is the ceiling setting?"
SINGLE = "What is the default timeout?"


def test_an_untriggered_question_is_retrieved_exactly_as_before():
    for mode in ("split", "wide", "wide_lite"):
        off, on = _retriever("off"), _retriever(mode)
        assert [chunk_key(d) for d in on.invoke(SINGLE)] == \
            [chunk_key(d) for d in off.invoke(SINGLE)]
        assert [n for _, n, _ in on.reranker.calls] == [20]


def test_split_reranks_each_part_against_itself_within_the_same_pairs_and_budget():
    r = _retriever("split")
    out = r.invoke(MULTI)
    calls = r.reranker.calls
    assert len(calls) == 2 and sum(n for _, n, _ in calls) == 20          # 20 pairs in all
    assert calls[0][0].startswith("Which redirect") and calls[1][0].startswith("where is")
    assert all(b == r.rerank_budget_s / 2 for _, _, b in calls)           # the 3 s budget, shared
    assert len(out) == 5
    texts = [d.page_content for d in out]
    # Interleaved: both parts are represented near the top.
    assert any("redirect" in t for t in texts[:2]) and any("ceiling" in t for t in texts[:2])


def test_split_uses_a_decomposer_when_given():
    r = _retriever("split", decomposer=lambda q: ["redirect limit exception",
                                                  "ceiling setting location", "cookie jar"])
    r.invoke(MULTI)
    assert [q for q, _, _ in r.reranker.calls] == ["redirect limit exception",
                                                   "ceiling setting location", "cookie jar"]
    assert sum(n for _, n, _ in r.reranker.calls) <= 20


def test_wide_and_wide_lite():
    wide = _retriever("wide")
    assert len(wide.invoke(MULTI)) == 8
    assert [n for _, n, _ in wide.reranker.calls] == [40]
    lite = _retriever("wide_lite")
    assert len(lite.invoke(MULTI)) == 8
    assert [n for _, n, _ in lite.reranker.calls] == [20]


def test_the_multi_part_switch(monkeypatch):
    from src import hybrid_retrieval as H

    monkeypatch.setenv("RAG_MULTI_PART", "off")
    monkeypatch.setattr(H, "MULTI_PART_MODE", "split")
    captured = {}

    class Fake(HybridRetriever):
        def __init__(self, **kw):
            captured.update(kw)
            super().__init__(**kw)

    monkeypatch.setattr(H, "HybridRetriever", Fake)
    monkeypatch.setattr("src.vector_store.load_vector_store", lambda d: None)
    monkeypatch.setattr("src.vector_store.count_chunks", lambda d: 0)
    monkeypatch.setattr(H, "BM25_AVAILABLE", False)
    monkeypatch.setattr("src.reranker.get_reranker", lambda: None)
    H.build_hybrid_retriever("unused")
    assert captured["multi_part_mode"] == "off"


# ── the comparison's selection rule (benchmark/v3/multipart_compare.py) ──────

def _summary(name, parts, lost=None, gate=0.1, rerank=1.3, llm=False, tokens=900):
    from benchmark.v3 import multipart_compare as M

    ok = gate <= M.LATENCY_GATE_S and rerank < M.RERANK_BUDGET_S - M.BUDGET_MARGIN_S
    return {"option": name, "uses_llm": llm, "all_parts_in_context": parts, "of": 15,
            "median_tokens_multi": tokens, "r1": parts >= M.R1_MIN, "r2_lost": lost or {},
            "r2": not lost, "latency_gate_value_s": gate, "expected_rerank_s_max": rerank,
            "latency_ok": ok, "eligible": parts >= M.R1_MIN and not lost and ok}


def test_selection_needs_r1_r2_and_the_latency_gate():
    from benchmark.v3 import multipart_compare as M

    assert M.select([_summary("A1", 5)])["winner"] is None                       # R1: 6/15
    assert M.select([_summary("B", 8, rerank=2.6)])["winner"] is None            # 2.6 >= 2.5 s
    assert M.select([_summary("B", 8, gate=1.2)])["winner"] is None              # gate 1.0 s
    assert M.select([_summary("A1", 7, lost={"x": [1, 0]})])["winner"] is None   # R2
    pick = M.select([_summary("A2", 7, llm=True), _summary("A1", 7), _summary("B-lite", 6)])
    assert pick["winner"] == "A1"                                                 # tie: no LLM


def test_llm_sub_questions_are_parsed_or_fall_back():
    from benchmark.v3 import multipart_compare as M

    assert M.parse_parts("1. Where is X set?\n2. How is Y used?", "q") == [
        "Where is X set?", "How is Y used?"]
    assert M.parse_parts("Only one line", "original") == ["original"]
    assert M.parse_parts("a\nb\nc\nd", "q") == ["a", "b", "c"]


def test_the_typo_correction_switch(monkeypatch):
    from src import hybrid_retrieval as H

    captured = {}

    class Fake(HybridRetriever):
        def __init__(self, **kw):
            captured.clear()
            captured.update(kw)
            super().__init__(**kw)

    monkeypatch.setattr(H, "HybridRetriever", Fake)
    monkeypatch.setattr("src.vector_store.load_vector_store", lambda d: None)
    monkeypatch.setattr("src.vector_store.count_chunks", lambda d: 0)
    monkeypatch.setattr(H, "BM25_AVAILABLE", False)
    monkeypatch.setattr("src.reranker.get_reranker", lambda: None)
    monkeypatch.delenv("RAG_TYPO_CORRECTION", raising=False)
    H.build_hybrid_retriever("unused")
    assert "correct_typos" not in captured                  # default: on
    monkeypatch.setenv("RAG_TYPO_CORRECTION", "off")
    H.build_hybrid_retriever("unused")
    assert captured["correct_typos"] is False
