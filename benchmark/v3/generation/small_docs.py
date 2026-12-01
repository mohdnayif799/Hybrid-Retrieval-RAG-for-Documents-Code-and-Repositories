"""
v4 Phase 4: the small-document arm of the generation eval (criteria S1-S3).

The v3 store mixes every source (1,222 chunks), so it never triggers
small-document mode. This arm asks each docs question against a store
holding ONLY its own document, which is what a user who uploads one file
sees:

* the 13 answerable dev questions whose gold lies in the PDF or the .txt
  (both under the 2,000-token small-document limit), each against its own document's store;
* the 8 unanswerable docs questions, each against the PDF's store and the
  .txt's store: 16 refusal checks.

Every answer goes through the production chain (src/rag_chain.py), which
must take the whole-document route: the arm refuses to run otherwise. Rows
hold verdicts, tokens and timings only, no text. Holdout is never read.
"""

from __future__ import annotations

import contextlib
import os

SMALL_DOCS = {
    "pdf": "Deep_Learning_Unit1_Quick_Notes.pdf",
    "txt": "space_planets_moons_advanced.txt",
}


@contextlib.contextmanager
def small_documents_on():
    """The mode is off by default in production (it failed S3); the arm measures it on."""
    previous = os.environ.get("RAG_SMALL_DOCS")
    os.environ["RAG_SMALL_DOCS"] = "on"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("RAG_SMALL_DOCS", None)
        else:
            os.environ["RAG_SMALL_DOCS"] = previous


def store_dir(project_root: str, key: str) -> str:
    return os.path.join(project_root, f"chroma_bench_v3_small_{key}")


def prepare_small_stores(chunks: list, project_root: str) -> dict:
    """One exact store per small document, built once and reused."""
    from benchmark.v3 import gold as G
    from benchmark.v3.evaluate import build_store
    from src import rag_chain
    from src.vector_store import count_chunks

    stores = {}
    for key, name in SMALL_DOCS.items():
        subset = [c for c in chunks if G.chunk_file(c) == name]
        if not subset:
            raise SystemExit(f"no chunks for {name} in the corpus")
        path = store_dir(project_root, key)
        if not (os.path.isdir(path) and count_chunks(path) == len(subset)):
            print(f"[gen-eval] building the {key} store ({len(subset)} chunks)", flush=True)
            build_store(subset, path, exact=True)
        with small_documents_on():
            pages = rag_chain.load_small_document_pages(path)
        if pages is None:
            raise SystemExit(f"{name} does not take the small-document route; check "
                             "RAG_SMALL_DOCS and the size limit")
        stores[key] = path
    return stores


def plan(queries: list, parents: dict) -> list[tuple[str, dict, str]]:
    """(row id, question, store key) for every check in the arm."""
    from benchmark.v3 import gold as G

    by_file = {name: key for key, name in SMALL_DOCS.items()}
    out = []
    for q in sorted(queries, key=lambda q: q["id"]):
        if q["domain"] != "docs":
            continue
        if q["qtype"] == "unanswerable":
            out.extend((f"{q['id']}@{key}", q, key) for key in SMALL_DOCS)
            continue
        files = {sp.file for sp in G.resolve_gold(q, parents)}
        if len(files) == 1 and next(iter(files)) in by_file:
            key = by_file[next(iter(files))]
            out.append((f"{q['id']}@{key}", q, key))
    return out


def run_arm(ctx, queries: list, parents: dict, stores: dict, judge_model: str,
            answer_question, judge_answer) -> dict:
    """Rows keyed '<id>@<doc>': verdict, answer stats, whole-document check."""
    rows = {}
    original = ctx.chroma_dir
    with small_documents_on():
        return _run_arm(ctx, queries, parents, stores, judge_model, answer_question,
                        judge_answer, rows, original)


def _run_arm(ctx, queries, parents, stores, judge_model, answer_question, judge_answer,
             rows, original) -> dict:
    from src.context_builder import WHOLE_DOCUMENT

    try:
        for row_id, q, key in plan(queries, parents):
            ctx.chroma_dir = stores[key]
            a = answer_question(ctx, q)
            whole = bool(a["docs"]) and all(
                d.metadata.get("retrieval") == WHOLE_DOCUMENT for d in a["docs"])
            if not whole:
                raise SystemExit(f"{row_id} did not take the small-document route")
            verdict = judge_answer(ctx, q, a["answer"], a["context_texts"], judge_model)
            rows[row_id] = {"id": q["id"], "doc": key, "qtype": q["qtype"],
                            "answerable": q["qtype"] != "unanswerable",
                            "whole_document": whole, "answer_stats": a["stats"],
                            "verdict": verdict}
            print(f"[gen-eval] small-doc {row_id} done", flush=True)
    finally:
        ctx.chroma_dir = original
    return rows


def estimate_usd(queries: list, parents: dict, chunks: list, prices: dict,
                 answer_model: str, judge_model: str) -> dict:
    """A generous estimate of the arm's new spend, printed before any call."""
    from benchmark.v3 import gold as G
    from src.context_builder import estimate_tokens, whole_documents

    doc_tokens = {key: sum(estimate_tokens(p.page_content) for p in whole_documents(
        [c for c in chunks if G.chunk_file(c) == name])) for key, name in SMALL_DOCS.items()}
    checks = plan(queries, parents)
    a_in, a_out = prices.get(answer_model, (0.0, 0.0))
    j_in, j_out = prices.get(judge_model, (0.0, 0.0))
    usd = 0.0
    for _, _, key in checks:
        # Calibrated on dev_typo's ledger (a judge prompt is about the context
        # plus 900 tokens), with margins: template, gold, output and thinking.
        prompt = doc_tokens[key] + 600                  # answer: template, question, labels
        usd += (prompt * a_in + 400 * a_out) / 1e6
        usd += ((doc_tokens[key] + 1500) * j_in + 200 * j_out) / 1e6   # judge: context + gold
    return {"checks": len(checks), "doc_tokens": doc_tokens, "usd": round(usd, 4)}
