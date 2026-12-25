"""
v4 Phase 4: what the answer prompt sees (src/context_builder.py and its use
in the retriever and the chain): neighbour expansion for list and summary
questions, and whole documents for small chats.
"""

import re

import pytest
from langchain_core.documents import Document

from src import context_builder as C
from src.chunking import chunk_documents
from src.hybrid_retrieval import BM25Index, HybridRetriever


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def page(text: str, source="notes.txt", page_no=0) -> Document:
    return Document(page_content=text, metadata={"source": source, "page": page_no,
                                                 "source_type": "upload"})


# One long paragraph, so the splitter's chunks overlap (by up to 200 characters).
LONG_TEXT = " ".join(f"word{j}" for j in range(900))


# ── merging and rebuilding ───────────────────────────────────────────────────

def test_whole_documents_rebuild_the_page_from_its_overlapping_chunks():
    chunks = chunk_documents([page(LONG_TEXT)])
    assert len(chunks) > 3                                    # several overlapping chunks
    rebuilt = C.whole_documents(list(reversed(chunks)))      # order of arrival does not matter
    assert len(rebuilt) == 1 and norm(rebuilt[0].page_content) == norm(LONG_TEXT)
    assert rebuilt[0].metadata["retrieval"] == C.WHOLE_DOCUMENT
    assert rebuilt[0].metadata["source"] == "notes.txt"


def test_pages_stay_separate_and_in_order():
    chunks = chunk_documents([page("second page text", "cv.pdf", 1),
                              page("first page text", "cv.pdf", 0)])
    rebuilt = C.whole_documents(chunks)
    assert [d.page_content for d in rebuilt] == ["first page text", "second page text"]
    context = C.whole_document_context(rebuilt)
    assert context.index("[cv.pdf, page 1]") < context.index("[cv.pdf, page 2]")


def test_the_small_document_limit():
    small = chunk_documents([page("a short note " * 50)])
    assert C.small_document_pages(small, limit=8000) is not None
    assert C.small_document_pages(small, limit=10) is None
    assert C.small_document_pages([], limit=8000) is None


# ── neighbours ───────────────────────────────────────────────────────────────

def _numbered(n_chunks, list_like_ids=()):
    docs = []
    for i in range(n_chunks):
        body = ("- item a\n- item b\n" if i in list_like_ids else "plain prose ") + f"chunk{i}"
        docs.append(Document(page_content=body, metadata={"source": "doc.docx", "page": 0,
                                                          "start_index": i * 100}))
    return docs


def test_neighbours_are_on_the_same_page_and_list_runs_extend_to_two():
    docs = _numbered(8, list_like_ids={5})
    other_page = Document(page_content="elsewhere", metadata={"source": "doc.docx", "page": 1,
                                                              "start_index": 0})
    index = C.NeighbourIndex(docs + [other_page])
    before, after = index.neighbours(docs[0])
    assert before == [] and [d.page_content for d in after][:1] == ["plain prose chunk1"]

    out = C.expand_with_neighbours([docs[4]], index)
    names = [d.page_content.split()[-1] for d in out]
    # chunk3 (prose) stops at ±1 on the left; chunk5 is list-like, so chunk6 is added too.
    assert names == ["chunk4", "chunk3", "chunk5", "chunk6"]
    assert all(d.metadata["retrieval"] == C.NEIGHBOUR for d in out[1:])
    assert "elsewhere" not in [d.page_content for d in out]


def test_expansion_is_capped_deduplicated_and_keeps_ranked_chunks_first():
    docs = _numbered(30)
    index = C.NeighbourIndex(docs)
    ranked = [docs[10], docs[11], docs[20], docs[25]]
    out = C.expand_with_neighbours(ranked, index, cap=6)
    assert out[:4] == ranked and len(out) == 6
    keys = [(d.metadata["page"], d.metadata["start_index"]) for d in out]
    assert len(keys) == len(set(keys))                        # chunk11 is not added twice


def test_context_is_unchanged_without_neighbours_and_merged_with_them():
    docs = chunk_documents([page(LONG_TEXT)])
    plain = docs[:3]
    assert C.build_context(plain) == "\n\n".join(d.page_content for d in plain)
    index = C.NeighbourIndex(docs)
    expanded = C.expand_with_neighbours([docs[2]], index)
    merged = C.build_context(expanded)
    # The three touching chunks become one passage, with no repeated overlap.
    assert norm(merged) == norm(C.merge_run(expanded))
    assert len(merged) < sum(len(d.page_content) for d in expanded)


# ── the retriever's intent gate ──────────────────────────────────────────────

class StubVector:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, query):
        return self.docs


def _retriever(**kw):
    docs = [Document(page_content=f"skill number {i} python testing",
                     metadata={"source": "doc.docx", "page": 0, "start_index": i * 100})
            for i in range(20)]
    # Spread-out chunks rank first, so their neighbours are not already there.
    ranked = docs[::4] + [d for i, d in enumerate(docs) if i % 4]
    return HybridRetriever(vector_retriever=StubVector(ranked), bm25_index=BM25Index(docs),
                           correct_typos=False, **kw)


def test_only_list_and_summary_questions_get_the_larger_context():
    r = _retriever(list_k=8, list_neighbours=False)
    assert len(r.invoke("What is the default timeout?")) == 5           # fact
    assert len(r.invoke("List all the skills")) == 8                     # list
    assert len(r.invoke("Summarise the onboarding notes")) == 8          # summary
    assert len(r.invoke("How does the retry behaviour work?")) == 5      # explain


def test_neighbours_are_added_for_list_questions_only():
    r = _retriever(list_k=5, list_neighbours=True)
    assert len(r.invoke("What is the default timeout?")) == 5
    listed = r.invoke("List all the skills")
    assert 5 < len(listed) <= C.MAX_CONTEXT_CHUNKS
    assert any(d.metadata.get("retrieval") == C.NEIGHBOUR for d in listed)


def test_the_list_context_switch_restores_the_plain_top_five(monkeypatch):
    from src import hybrid_retrieval as H

    monkeypatch.setenv("RAG_LIST_CONTEXT", "off")
    monkeypatch.setattr(H, "LIST_K", 10)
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
    assert captured["list_k"] == H.FINAL_K and captured["list_neighbours"] is False


# ── small-document mode, end to end (the resume case) ────────────────────────

RESUME = """Jordan Example
Software engineer

Skills
- Python and SQL
- Kubernetes and Terraform
- Data pipelines with Airflow
- Technical writing

Experience
Platform engineer at Example Corp, 2021 to 2024. Built the deployment pipeline
and the on-call runbooks. Led the migration from virtual machines to containers.

Education
BSc Computer Science, Example University, 2020.

Projects
""" + "\n".join(f"- Project {i}: a small tool for internal reporting and alerts." for i in range(12))


@pytest.fixture
def resume_store(tmp_path, monkeypatch):
    pytest.importorskip("chromadb")
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from src import vector_store

    monkeypatch.setattr(vector_store, "get_embeddings", lambda: DeterministicFakeEmbedding(size=8))
    chunks = chunk_documents([page(RESUME, "jordan_resume.txt")])
    assert len(chunks) > 1                     # long enough that retrieval would cut it
    chroma_dir = str(tmp_path / "chroma_db_resume")
    vector_store.load_vector_store(chroma_dir).add_documents(chunks)
    yield chroma_dir
    vector_store.evict_store(chroma_dir)


def test_a_list_question_on_a_resume_sees_the_whole_document(resume_store, monkeypatch, capsys):
    """Small-document mode (on by default since its re-test passed)."""
    from src import rag_chain
    from src.citations import build_inline_citations

    monkeypatch.setenv("RAG_SMALL_DOCS", "on")

    def no_retrieval(*args, **kwargs):
        raise AssertionError("small-document mode must not retrieve")

    monkeypatch.setattr(rag_chain, "build_hybrid_retriever", no_retrieval)
    prompts = []

    class Reply:
        text = "Python and SQL; Kubernetes and Terraform; Airflow; technical writing."

    def fake_llm(prompt, system=None):
        prompts.append(prompt)
        return Reply()

    chain = rag_chain.build_rag_chain("unused", "m", resume_store, llm=fake_llm)
    result = chain.invoke({"input": "list all the skills", "chat_history": []})

    assert len(prompts) == 1                                     # no rewrite, one answer call
    for line in RESUME.splitlines():
        if line.strip():
            assert line.strip() in prompts[0]                    # the whole document is there
    assert all(d.metadata["retrieval"] == C.WHOLE_DOCUMENT for d in result["context"])
    assert "whole document" in build_inline_citations(result["context"])
    err = capsys.readouterr().err
    assert "mode=whole_document" in err and "Python" not in err  # logs carry no text


def test_small_document_mode_is_on_by_default_and_can_be_switched_off(resume_store, monkeypatch):
    from src import rag_chain

    monkeypatch.delenv("RAG_SMALL_DOCS", raising=False)
    assert rag_chain.load_small_document_pages(resume_store) is not None
    monkeypatch.setenv("RAG_SMALL_DOCS", "off")
    assert rag_chain.load_small_document_pages(resume_store) is None


def test_the_small_document_limit_is_2000_tokens():
    assert C.SMALL_DOC_TOKENS == 2000
    just_over = chunk_documents([page("word " * 1700)])          # about 2,125 tokens
    assert C.small_document_pages(just_over) is None


# A resume whose skills list is long enough to run across several chunks:
# the shape of the bug that started this project (a list cut at 5 chunks).
SKILL_AREAS = ["Python", "SQL", "Kubernetes", "Terraform", "Airflow", "Kafka", "Spark", "Grafana",
               "Prometheus", "Ansible", "Docker", "PostgreSQL", "Redis", "Elasticsearch", "React",
               "TypeScript", "Go", "Rust", "Bash", "Linux", "AWS", "GCP", "Azure", "Jenkins",
               "GitHub Actions", "Snowflake", "dbt", "Airbyte", "FastAPI", "Django"]
SKILL_LINES = [f"- {area}: {i + 2} years of hands-on production use and code review"
               for i, area in enumerate(SKILL_AREAS)]
LONG_RESUME = ("Jordan Example\nSoftware engineer\n\nSkills\n" + "\n".join(SKILL_LINES)
               + "\n\nExperience\n" + "\n".join(
                   f"Role {i}: platform engineer, built deployment pipelines, on-call runbooks "
                   f"and migration plans for team {i}." for i in range(30)))


@pytest.fixture
def long_resume_store(tmp_path, monkeypatch):
    pytest.importorskip("chromadb")
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from src import reranker, vector_store

    # DeterministicFakeEmbedding seeds from a SHA-256 of the text: stable rankings.
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: DeterministicFakeEmbedding(size=8))
    monkeypatch.setattr(reranker, "get_reranker", lambda: None)   # fused order; no model download
    chunks = chunk_documents([page(LONG_RESUME, "jordan_resume.txt")])
    assert len(chunks) > 5                       # more chunks than the plain top 5
    chroma_dir = str(tmp_path / "chroma_db_long_resume")
    vector_store.load_vector_store(chroma_dir).add_documents(chunks)
    yield chroma_dir
    vector_store.evict_store(chroma_dir)


def _ask(chroma_dir, question):
    from src import rag_chain

    prompts = []

    class Reply:
        text = "The skills are listed above."

    def fake_llm(prompt, system=None):
        prompts.append(prompt)
        return Reply()

    result = rag_chain.build_rag_chain("unused", "m", chroma_dir, llm=fake_llm).invoke(
        {"input": question, "chat_history": []})
    return prompts[0], result


def test_with_small_document_mode_off_the_resume_list_comes_through_list_context(
        long_resume_store, monkeypatch, capsys):
    """The original bug, on the shipped path: a list question about a resume
    whose list spans chunks, answered from retrieval. The list context
    (intent list -> neighbours) brings every skill; the plain top 5 does not."""
    monkeypatch.setenv("RAG_SMALL_DOCS", "off")       # this test is about the retrieval path

    monkeypatch.setenv("RAG_LIST_CONTEXT", "off")
    plain_prompt, _ = _ask(long_resume_store, "list all the skills")
    assert sum(line in plain_prompt for line in SKILL_LINES) < len(SKILL_LINES)

    monkeypatch.delenv("RAG_LIST_CONTEXT")
    prompt, result = _ask(long_resume_store, "list all the skills")
    assert all(line in prompt for line in SKILL_LINES)          # every skill reaches the model
    assert any(d.metadata.get("retrieval") == C.NEIGHBOUR for d in result["context"])
    assert all(d.metadata.get("retrieval") != C.WHOLE_DOCUMENT for d in result["context"])
    assert "intent=list" in capsys.readouterr().err
