"""
v4 Phase 3 measurement: the typo corrector and the intent rules, on DEV only.

    python -m benchmark.v3.query_eval --store chroma_bench_v3_gen [--archive PATH]

Writes benchmark/v3/results_phase3.json. It scores exactly the pre-registered
criteria in docs/DECISIONS.md ("v4 Phase 3"):

1. clean questions (120 non-misspelled dev questions): which ones the
   corrector changes, and for changed answerable ones whether Hit@5 holds.
   Every clean question is also retrieved through the production path with
   correction on and off, and the top 5 compared;
2. the frozen synthetic typo set (typo_variants.py --verify runs first):
   loss, recovered, breakages, split by real-word and non-word typos;
3. the 7 real misspelled dev questions, one by one;
4. latency of correction: a 1,000-chunk synthetic store (as in the unit
   test) and the real 1,222-chunk v3 store, index build time separately;
plus intent accuracy per class and the confusions by id, against
intent_labels.yaml (labeler claude-ai, not a human).

Holdout is never read. The results file holds ids, counts, ranks and
booleans: no question, answer or chunk text, and no corrected query.

The retrieval helpers here are shared with
benchmark/v3/generation/rewrite_compare.py (the LLM rewrite arm, laptop),
so both arms are scored by the same code on the same store.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import statistics
import sys
import time
from dataclasses import dataclass, field

V3_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(V3_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.v3 import gold as G
from benchmark.v3 import stats as S

RESULTS_PATH = os.path.join(V3_DIR, "results_phase3.json")
LABELS_PATH = os.path.join(V3_DIR, "intent_labels.yaml")
STORE_DIR = os.path.join(PROJECT_ROOT, "chroma_bench_v3_gen")
LATENCY_BUDGET_MS = 20.0
LATENCY_REPEATS = 5


# ── setup ────────────────────────────────────────────────────────────────────

@dataclass
class Setup:
    chunks: list
    queries: list                     # dev questions, dataset order
    resolved: dict                    # id -> dataset.Resolved
    pos: dict                         # chunk key -> index
    on: object                        # production retriever (correct_typos=True)
    off: object                       # the same retriever with correction off
    typo: dict                        # the frozen typo set
    chroma_dir: str
    _memo: dict = field(default_factory=dict)

    @property
    def by_id(self) -> dict:
        return {q["id"]: q for q in self.queries}


def prepare_store(chunks: list, store: str | None) -> str:
    from benchmark.v3.evaluate import build_store
    from src.vector_store import count_chunks

    path = store or STORE_DIR
    if os.path.isdir(path):
        n = count_chunks(path)
        if n != len(chunks):
            raise SystemExit(f"{path} holds {n} chunks, expected {len(chunks)}: delete that "
                             "folder and rerun to rebuild it.")
        print(f"[phase3] reusing the eval store ({n} chunks)", flush=True)
        return path
    print(f"[phase3] building the exact eval store ({len(chunks)} chunks, a few minutes "
          "the first time)", flush=True)
    return build_store(chunks, path, exact=True)


def load(archive: str | None = None, store: str | None = None) -> Setup:
    from benchmark.v3 import dataset as D
    from benchmark.v3 import freeze, typo_variants
    from benchmark.v3.corpus import load_corpus
    from src.hybrid_retrieval import HybridRetriever, build_hybrid_retriever, chunk_key

    freeze.verify()
    typo = typo_variants.verify()
    splits = freeze.load_split_assignments()
    chunks, parents, _meta = load_corpus(archive)
    queries = [q for q in D.load()["queries"] if splits[q["id"]] == "dev"]
    resolved, errors = D.resolve_all(queries, chunks, parents, G.NearDuplicates(chunks))
    if errors:
        raise RuntimeError("dataset failed validation:\n  " + "\n  ".join(errors))
    chroma_dir = prepare_store(chunks, store)
    on = build_hybrid_retriever(chroma_dir)
    if not isinstance(on, HybridRetriever) or on.bm25_index is None or on.reranker is None:
        raise SystemExit("the production retriever came back without BM25 or the reranker")
    if not on.correct_typos:
        raise SystemExit("production has typo correction off; this measures it on")
    on.reranker.score("warm-up", ["warm-up"], budget_s=60.0)
    off = on.model_copy(update={"correct_typos": False})
    return Setup(chunks=chunks, queries=queries, resolved=resolved,
                 pos={chunk_key(c): i for i, c in enumerate(chunks)},
                 on=on, off=off, typo=typo, chroma_dir=chroma_dir)


def ranked(setup: Setup, retriever, query: str) -> list[int]:
    from src.hybrid_retrieval import chunk_key

    docs = retriever.invoke(query)
    return [setup.pos[chunk_key(d)] for d in docs]


def search_plain(setup: Setup, query: str) -> list[int]:
    """Production retrieval of exactly this string (no correction), memoised."""
    if query not in setup._memo:
        setup._memo[query] = ranked(setup, setup.off, query)
    return setup._memo[query]


def metrics(top: list[int], resolved) -> dict:
    gold = resolved.expanded
    return {"rank": G.first_rank(top, gold), "hit@1": float(G.hit_at(top, gold, 1)),
            "hit@5": float(G.hit_at(top, gold, 5)), "mrr@5": G.mrr_at(top, gold, 5)}


def typo_word(item: dict) -> str:
    m = re.match(r"[A-Za-z]+", item["question"][item["word_start"]:])
    return m.group() if m else ""


def same_text(a: str, b: str) -> bool:
    """Equal up to case, spacing and trailing punctuation."""
    norm = lambda s: re.sub(r"\s+", " ", s).strip().rstrip("?.!").strip().lower()
    return norm(a) == norm(b)


def mean(rows: list, key: str) -> float:
    return round(sum(r[key] for r in rows) / len(rows), 4) if rows else 0.0


# ── 1. clean questions ───────────────────────────────────────────────────────

def clean_guard(setup: Setup) -> dict:
    log = io.StringIO()
    on = setup.on.model_copy(update={"log_stream": log})
    rows, changed, top5_differs = {}, [], []
    for q in setup.queries:
        if q["qtype"] == "misspelled":
            continue
        corrected, fixes = setup.on.correct_query(q["question"])
        top_off = search_plain(setup, q["question"])[:5]
        top_on = ranked(setup, on, q["question"])[:5]
        row = {"qtype": q["qtype"], "changed": corrected != q["question"], "fixes": fixes,
               "top5_identical": top_off == top_on}
        if q["qtype"] != "unanswerable":
            r = setup.resolved[q["id"]]
            row["hit@5_off"] = metrics(top_off, r)["hit@5"]
            row["hit@5_on"] = metrics(top_on, r)["hit@5"]
        if row["changed"]:
            changed.append(q["id"])
        if not row["top5_identical"]:
            top5_differs.append(q["id"])
        rows[q["id"]] = row
    answerable_changed = [i for i in changed if rows[i]["qtype"] != "unanswerable"]
    lost = [i for i in answerable_changed if rows[i]["hit@5_on"] < rows[i]["hit@5_off"]]
    logged = sum(1 for line in log.getvalue().splitlines() if "typo_fixes=" in line)
    return {
        "n": len(rows),
        "n_answerable": sum(1 for r in rows.values() if r["qtype"] != "unanswerable"),
        "changed": changed,
        "changed_answerable": answerable_changed,
        "changed_unanswerable": [i for i in changed if i not in answerable_changed],
        "changed_answerable_lost_hit5": lost,
        "top5_differs": top5_differs,
        "unchanged_with_different_top5": [i for i in top5_differs if i not in changed],
        "log_lines_with_typo_fixes": logged,
        "pass": not lost,
        "generation_rerun_needed": bool(changed),
        "per_question": rows,
    }


# ── 2. synthetic typo set ────────────────────────────────────────────────────

def typo_report(setup: Setup, idx_seed: int = S.DEFAULT_SEED) -> dict:
    from src.query_understanding import english_words, is_english

    corrector = setup.on._typo_corrector()
    words = english_words()
    by_id = setup.by_id
    rows = {}
    for item in setup.typo["items"]:
        src = by_id[item["source_id"]]
        r = setup.resolved[src["id"]]
        corrected, fixes = setup.on.correct_query(item["question"])
        word = typo_word(item).lower()
        rows[item["id"]] = {
            "source_id": src["id"], "qtype": item["qtype"], "edit": item["edit"],
            "real_word": word in corrector.frequency or is_english(word, words),
            "typo_in_corpus": word in corrector.frequency,
            "changed": corrected != item["question"], "fixes": fixes,
            "restored": corrected == src["question"],
            "source": metrics(search_plain(setup, src["question"]), r),
            "off": metrics(search_plain(setup, item["question"]), r),
            "on": metrics(ranked(setup, setup.on, item["question"]), r),
        }
    return summarise_typos(rows, idx_seed)


def summarise_typos(rows: dict, idx_seed: int = S.DEFAULT_SEED) -> dict:
    ids = list(rows)
    src = [rows[i]["source"]["hit@5"] for i in ids]
    off = [rows[i]["off"]["hit@5"] for i in ids]
    on = [rows[i]["on"]["hit@5"] for i in ids]
    loss = sum(src) - sum(off)
    recovered = sum(on) - sum(off)
    breakages = [i for i in ids if rows[i]["off"]["hit@5"] > rows[i]["on"]["hit@5"]]
    small = loss < 4
    criterion = ("no typo variant loses its Hit@5 (loss < 4 hits)" if small
                 else "recovered >= loss / 2")
    passed = (not breakages) if small else (recovered >= loss / 2)
    idx = S.resample_matrix(len(ids), S.DEFAULT_RESAMPLES, idx_seed)

    def group(pred) -> dict:
        sel = [i for i in ids if pred(rows[i])]
        g = [rows[i] for i in sel]
        return {"n": len(sel),
                "hit@5_source": sum(r["source"]["hit@5"] for r in g),
                "hit@5_off": sum(r["off"]["hit@5"] for r in g),
                "hit@5_on": sum(r["on"]["hit@5"] for r in g),
                "changed": sum(r["changed"] for r in g),
                "restored": sum(r["restored"] for r in g)}

    by_edit = {e: group(lambda r, e=e: r["edit"] == e)
               for e in sorted({r["edit"] for r in rows.values()})}
    by_qtype = {t: group(lambda r, t=t: r["qtype"] == t)
                for t in sorted({r["qtype"] for r in rows.values()})}
    return {
        "n": len(ids),
        "hit@5": {"source": sum(src), "off": sum(off), "on": sum(on)},
        "loss": loss, "recovered": recovered, "criterion": criterion, "pass": passed,
        "breakages": breakages,
        "recovered_ids": [i for i in ids if rows[i]["on"]["hit@5"] > rows[i]["off"]["hit@5"]],
        "lost_ids": [i for i in ids if rows[i]["source"]["hit@5"] > rows[i]["off"]["hit@5"]],
        "means": {arm: {m: round(sum(rows[i][arm][m] for i in ids) / len(ids), 4)
                        for m in ("hit@1", "hit@5", "mrr@5")}
                  for arm in ("source", "off", "on")},
        "on_minus_off_hit5": S.paired_diff_ci(on, off, idx),
        "on_minus_off_mrr5": S.paired_diff_ci([rows[i]["on"]["mrr@5"] for i in ids],
                                              [rows[i]["off"]["mrr@5"] for i in ids], idx),
        "real_word": group(lambda r: r["real_word"]),
        "non_word": group(lambda r: not r["real_word"]),
        "by_edit": by_edit, "by_qtype": by_qtype,
        "changed": sum(r["changed"] for r in rows.values()),
        "restored": sum(r["restored"] for r in rows.values()),
        "per_item": rows,
    }


# ── 3. the real misspelled questions ─────────────────────────────────────────

def misspelled_report(setup: Setup) -> dict:
    rows = {}
    for q in setup.queries:
        if q["qtype"] != "misspelled":
            continue
        r = setup.resolved[q["id"]]
        corrected, fixes = setup.on.correct_query(q["question"])
        rows[q["id"]] = {"changed": corrected != q["question"], "fixes": fixes,
                         "off": metrics(search_plain(setup, q["question"]), r),
                         "on": metrics(ranked(setup, setup.on, q["question"]), r)}
    return {"n": len(rows),
            "hit@5_off": sum(r["off"]["hit@5"] for r in rows.values()),
            "hit@5_on": sum(r["on"]["hit@5"] for r in rows.values()),
            "hit@1_off": sum(r["off"]["hit@1"] for r in rows.values()),
            "hit@1_on": sum(r["on"]["hit@1"] for r in rows.values()),
            "per_question": rows}


# ── 4. latency ───────────────────────────────────────────────────────────────

def synthetic_tokens(n_chunks: int = 1000, words_per_chunk: int = 120, seed: int = 7):
    """The unit test's 1,000-chunk store: random English words, seeded."""
    from src.query_understanding import english_words

    rng = random.Random(seed)
    words = sorted(english_words())
    chunks = [[rng.choice(words) for _ in range(words_per_chunk)] for _ in range(n_chunks)]
    queries = []
    for i in range(200):
        w = rng.choice(words)
        if len(w) >= 6:
            w = w[:2] + w[3:]
        queries.append(f"how does the {w} option work for request number {i}")
    return chunks, queries


def time_correction(corrector, queries: list[str], repeats: int) -> dict:
    times = []
    for _ in range(repeats):
        for q in queries:
            t = time.perf_counter()
            corrector.correct(q)
            times.append(1000 * (time.perf_counter() - t))
    q20 = statistics.quantiles(times, n=20)
    return {"calls": len(times), "p50_ms": round(statistics.median(times), 3),
            "p95_ms": round(q20[18], 3), "max_ms": round(max(times), 3)}


def index_memory(tokens) -> dict:
    """Memory a fresh corrector holds after its build (traced Python allocations)."""
    import gc
    import tracemalloc

    from src.query_understanding import TypoCorrector

    gc.collect()
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    corrector = TypoCorrector.from_tokens(tokens)
    held, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del corrector
    return {"held_mb": round((held - before) / 1e6, 1), "build_peak_mb": round((peak - before) / 1e6, 1)}


def latency_report(setup: Setup) -> dict:
    from src.query_understanding import TypoCorrector

    chunks, synth_queries = synthetic_tokens()
    t = time.perf_counter()
    synth = TypoCorrector.from_tokens(chunks)
    synth_build = 1000 * (time.perf_counter() - t)
    tokens = setup.on.bm25_index._corpus_tokens
    t = time.perf_counter()
    real = TypoCorrector.from_tokens(tokens)
    real_build = 1000 * (time.perf_counter() - t)
    real_queries = ([q["question"] for q in setup.queries]
                    + [i["question"] for i in setup.typo["items"]])
    s = time_correction(synth, synth_queries, LATENCY_REPEATS)
    r = time_correction(real, real_queries, LATENCY_REPEATS)
    memory = index_memory(tokens)
    return {
        "budget_p95_ms": LATENCY_BUDGET_MS,
        "synthetic_1000": {"chunks": len(chunks), "vocabulary": len(synth),
                           "build_ms": round(synth_build, 1), **s},
        "v3_store": {"chunks": len(tokens), "vocabulary": len(real),
                     "build_ms": round(real_build, 1), "queries": "dev + typo set", **r,
                     "index_keys": real.index_size(), "index_array_mb": round(real.index_bytes() / 1e6, 2),
                     **memory},
        "pass": s["p95_ms"] < LATENCY_BUDGET_MS,
    }


# ── intent ───────────────────────────────────────────────────────────────────

def intent_report(queries: list, labels_path: str = LABELS_PATH) -> dict:
    import yaml

    from src.query_understanding import INTENTS, detect_intent

    with open(labels_path, encoding="utf-8") as handle:
        doc = yaml.safe_load(handle)
    labels = doc["labels"]
    if set(labels) != {q["id"] for q in queries}:
        raise SystemExit("intent_labels.yaml does not cover exactly the dev questions")
    pred = {q["id"]: detect_intent(q["question"]) for q in queries}
    per_class = {}
    for c in INTENTS:
        labelled = [i for i in labels if labels[i] == c]
        predicted = [i for i in pred if pred[i] == c]
        hit = [i for i in labelled if pred[i] == c]
        per_class[c] = {"labelled": len(labelled), "predicted": len(predicted),
                        "correct": len(hit),
                        "recall": round(len(hit) / len(labelled), 4) if labelled else None,
                        "precision": round(len(hit) / len(predicted), 4) if predicted else None}
    confusions = [{"id": i, "label": labels[i], "rule": pred[i]}
                  for i in sorted(labels) if labels[i] != pred[i]]
    matrix = {a: {b: sum(1 for i in labels if labels[i] == a and pred[i] == b)
                  for b in INTENTS} for a in INTENTS}
    correct = sum(1 for i in labels if labels[i] == pred[i])
    return {"labeler": doc.get("labeler"), "n": len(labels), "correct": correct,
            "accuracy": round(correct / len(labels), 4), "per_class": per_class,
            "matrix_label_by_rule": matrix, "confusions": confusions}


# ── main ─────────────────────────────────────────────────────────────────────

def fingerprint() -> dict:
    from benchmark.v3.evaluate import fingerprint as fp

    return fp()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", help="local psf/requests tarball at the pinned commit")
    parser.add_argument("--store", help="exact eval store directory (default: chroma_bench_v3_gen)")
    parser.add_argument("--out", default=RESULTS_PATH)
    args = parser.parse_args(argv)

    started = time.time()
    setup = load(args.archive, args.store)
    print("[phase3] 1/5 clean questions", flush=True)
    clean = clean_guard(setup)
    print("[phase3] 2/5 synthetic typo set", flush=True)
    typos = typo_report(setup)
    print("[phase3] 3/5 real misspelled questions", flush=True)
    real = misspelled_report(setup)
    print("[phase3] 4/5 latency", flush=True)
    latency = latency_report(setup)
    print("[phase3] 5/5 intent", flush=True)
    intent = intent_report(setup.queries)
    from src import query_understanding as Q

    report = {
        "scored_split": "dev",
        "store": os.path.basename(setup.chroma_dir),
        "fingerprint": fingerprint(),
        "corrector": {"min_word": Q.MIN_WORD, "max_distance_short": Q.MAX_DISTANCE_SHORT,
                      "max_distance_long": Q.MAX_DISTANCE_LONG, "long_word": Q.LONG_WORD,
                      "ambiguity_ratio": Q.AMBIGUITY_RATIO,
                      "english_words": len(Q.english_words())},
        "criteria": {"1_clean": clean["pass"], "2_synthetic": typos["pass"],
                     "4_latency": latency["pass"]},
        "clean": clean, "synthetic": typos, "misspelled": real, "latency": latency,
        "intent": intent, "seconds": round(time.time() - started, 1),
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
        handle.write("\n")
    print_summary(report)
    print(f"written: {os.path.relpath(args.out, PROJECT_ROOT)}")
    return 0


def print_summary(r: dict) -> None:
    c, t, m, lat, it = r["clean"], r["synthetic"], r["misspelled"], r["latency"], r["intent"]
    print(f"\n1. clean: {len(c['changed'])} of {c['n']} changed "
          f"(answerable {c['changed_answerable']}, unanswerable {c['changed_unanswerable']}); "
          f"lost Hit@5: {c['changed_answerable_lost_hit5']}; "
          f"unchanged with a different top 5: {c['unchanged_with_different_top5']} -> "
          f"{'PASS' if c['pass'] else 'FAIL'}")
    print(f"2. synthetic ({t['n']}): Hit@5 source {t['hit@5']['source']}, typo {t['hit@5']['off']}, "
          f"corrected {t['hit@5']['on']}; loss {t['loss']}, recovered {t['recovered']}; "
          f"breakages {t['breakages']}; [{t['criterion']}] -> {'PASS' if t['pass'] else 'FAIL'}")
    print(f"   real-word {t['real_word']}  non-word {t['non_word']}")
    print(f"3. real misspelled ({m['n']}): Hit@5 {m['hit@5_off']} -> {m['hit@5_on']}")
    for qid, row in m["per_question"].items():
        print(f"   {qid}: rank {row['off']['rank']} -> {row['on']['rank']}, "
              f"changed={row['changed']} fixes={row['fixes']}")
    s, v = lat["synthetic_1000"], lat["v3_store"]
    print(f"4. latency p95: {s['p95_ms']} ms on 1,000 chunks (build {s['build_ms']} ms), "
          f"{v['p95_ms']} ms on {v['chunks']} chunks (build {v['build_ms']} ms, "
          f"{v['held_mb']} MB held, {v['build_peak_mb']} MB peak while building) -> "
          f"{'PASS' if lat['pass'] else 'FAIL'}")
    print(f"intent ({it['labeler']} labels): {it['correct']}/{it['n']} "
          f"= {it['accuracy']:.1%}; per class "
          + ", ".join(f"{k} {v['correct']}/{v['labelled']}" for k, v in it["per_class"].items()))
    print("   confusions: " + ", ".join(f"{x['id']} {x['label']}->{x['rule']}"
                                        for x in it["confusions"]))


if __name__ == "__main__":
    sys.exit(main())
