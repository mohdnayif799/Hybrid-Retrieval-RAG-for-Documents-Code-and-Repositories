"""
v4 Phase 5b: compare retrieval options for multi-part questions on DEV
(the pre-registered criteria R1, R2 and the latency gate in docs/DECISIONS.md).

    python -m benchmark.v3.multipart_compare --store chroma_bench_v3_gen
    python -m benchmark.v3.multipart_compare --llm-split --max-usd 0.05     # laptop: adds A2

Options, applied only to questions the pre-registered trigger fires on:
* A1 / A1-k8: rule-based split (src/query_understanding.split_parts), a pool
  and rerank per part (20 pairs in all), interleaved; k = 5 or 8.
* A2 / A2-k8 (only with --llm-split, needs a Gemini key): flash-lite splits
  the question into self-contained sub-questions (cached); otherwise as A1.
* B: wide pool (100 per retriever), 40 rerank pairs, k = 8.
* B-lite: k = 8 from today's 20 rerank pairs.

Measured: how many of the 15 multi-part questions have every part in the
context (R1: at least 6/15); the recall of the reranker's input; context
tokens; R2 (no triggered question outside the 15 loses a gold part); and
latency: the larger of the measured added time and a Cloud Run estimate
(rerank at 0.065 s per pair; other added work scaled by the Cloud Run /
sandbox per-pair ratio), gate 1.0 s; an option whose expected rerank time
on Cloud Run is 2.5 s or more fails (within 0.5 s of the 3 s budget).

Writes benchmark/v3/results_phase5b_compare.json (ids, counts, timings; no
text). Holdout is never read.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

V3_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(V3_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.v3 import query_eval as Q

RESULTS_PATH = os.path.join(V3_DIR, "results_phase5b_compare.json")
CLOUD_RUN_S_PER_PAIR = 0.065       # upper end of 1.0-1.3 s for 20 pairs on 1 vCPU
RERANK_BUDGET_S = 3.0
BUDGET_MARGIN_S = 0.5
LATENCY_GATE_S = 1.0
R1_MIN = 6
TIMING_REPEATS = 3

OPTIONS = {
    "A1": {"multi_part_mode": "split", "multi_part_k": 5},
    "A1-k8": {"multi_part_mode": "split", "multi_part_k": 8},
    "B": {"multi_part_mode": "wide"},
    "B-lite": {"multi_part_mode": "wide_lite"},
}
LLM_OPTIONS = {
    "A2": {"multi_part_mode": "split", "multi_part_k": 5},
    "A2-k8": {"multi_part_mode": "split", "multi_part_k": 8},
}

DECOMPOSE_MODEL = "gemini-3.5-flash-lite"
DECOMPOSE_CONFIG = {"thinking_level": "minimal", "temperature": 0.0}
DECOMPOSE_TEMPLATE = """Split this question into the separate questions it asks, for a document search system.

Rules:
1. Return 2 or 3 sub-questions, one per line, and nothing else.
2. Each sub-question must be self-contained: replace words like "it", "that", "they" and "this" with what they refer to.
3. Keep code identifiers, file names, numbers and quoted text exactly as written.
4. Do not answer the question and do not add information.

Question: {question}

Sub-questions:"""


class TimedReranker:
    """Wraps the reranker to count pairs and time each scoring call."""

    def __init__(self, inner):
        self.inner = inner
        self.pairs = 0
        self.seconds = 0.0

    def score(self, query, passages, budget_s=None):
        t = time.perf_counter()
        try:
            return self.inner.score(query, passages, budget_s=budget_s)
        finally:
            self.seconds += time.perf_counter() - t
            self.pairs += len(passages)

    def reset(self):
        self.pairs, self.seconds = 0, 0.0


def parse_parts(text: str, original: str) -> list[str]:
    lines = [ln.strip().lstrip("-*0123456789.) ").strip() for ln in (text or "").splitlines()]
    lines = [ln for ln in lines if ln and len(ln) <= 300]
    return lines[:3] if len(lines) >= 2 else [original]


def measure(setup: Q.Setup, retriever, questions: list, repeats: int = TIMING_REPEATS) -> dict:
    """Per question: context ids, tokens, parts, candidate recall, timings."""
    from src.context_builder import build_context, estimate_tokens
    from src.hybrid_retrieval import chunk_key

    timed = TimedReranker(retriever.reranker)
    r = retriever.model_copy(update={"reranker": timed})
    out = {}
    for q in questions:
        totals, rerank_s, docs = [], [], None
        for _ in range(repeats):
            timed.reset()
            t = time.perf_counter()
            docs = r.invoke(q["question"])
            totals.append(time.perf_counter() - t)
            rerank_s.append(timed.seconds)
        ctx = [setup.pos[chunk_key(d)] for d in docs]
        row = {"chunks": len(ctx), "tokens": estimate_tokens(build_context(docs)),
               "pairs": timed.pairs, "seconds": round(statistics.median(totals), 4),
               "rerank_seconds": round(statistics.median(rerank_s), 4),
               "triggered": r.multi_part_active(q["question"])}
        if q["qtype"] != "unanswerable":
            res = setup.resolved[q["id"]]
            row["n_parts"] = res.n_parts
            row["parts"] = len({p for i in ctx for p in res.expanded.get(i, ())})
            row["all_parts"] = row["parts"] == res.n_parts
            if row["triggered"] and r.multi_part_mode == "split":
                cands = []
                for part, pool in zip(r.question_parts(q["question"]), r.split_pools(q["question"])):
                    cands += pool[: r.rerank_k // len(r.question_parts(q["question"]))]
            elif row["triggered"] and r.multi_part_mode == "wide":
                cands = r._pool(r.correct_query(q["question"])[0], 100)[:40]
            else:
                cands = r.candidate_pool(q["question"])[: r.rerank_k]
            cand_ids = {setup.pos[chunk_key(d)] for d in cands}
            row["candidate_recall"] = round(
                len({p for i in cand_ids for p in res.expanded.get(i, ())}) / res.n_parts, 4)
        out[q["id"]] = row
    return out


def summarise(name: str, rows: dict, today: dict, multi: list, others: list,
              per_pair_sandbox: float, uses_llm: bool, llm_seconds: dict | None = None) -> dict:
    triggered = [i for i, r in rows.items() if r["triggered"]]
    all_parts = sum(rows[i]["all_parts"] for i in multi)
    lost = {i: [today[i]["parts"], rows[i]["parts"]] for i in others
            if rows[i].get("parts", 0) < today[i].get("parts", 0)}
    added, cloud, expected_rerank = [], [], []
    for i in triggered:
        r, t = rows[i], today[i]
        llm = (llm_seconds or {}).get(i, 0.0)
        measured = r["seconds"] - t["seconds"] + llm
        non_rerank = max(0.0, (r["seconds"] - r["rerank_seconds"]) - (t["seconds"] - t["rerank_seconds"]))
        scale = CLOUD_RUN_S_PER_PAIR / per_pair_sandbox if per_pair_sandbox > 0 else 1.0
        cloud_added = (r["pairs"] - t["pairs"]) * CLOUD_RUN_S_PER_PAIR + non_rerank * scale + llm
        added.append(measured)
        cloud.append(cloud_added)
        expected_rerank.append(r["pairs"] * CLOUD_RUN_S_PER_PAIR)
    med = lambda v: round(statistics.median(v), 3) if v else 0.0
    gate_value = max(med(added), med(cloud))
    max_rerank = round(max(expected_rerank), 3) if expected_rerank else 0.0
    latency_ok = gate_value <= LATENCY_GATE_S and max_rerank < RERANK_BUDGET_S - BUDGET_MARGIN_S
    tokens = med([rows[i]["tokens"] for i in multi])
    return {
        "option": name, "uses_llm": uses_llm,
        "all_parts_in_context": all_parts, "of": len(multi),
        "all_parts_ids": sorted(i for i in multi if rows[i]["all_parts"]),
        "candidate_recall_mean": round(statistics.mean(rows[i]["candidate_recall"] for i in multi), 4),
        "median_tokens_multi": tokens,
        "r1": all_parts >= R1_MIN, "r2_lost": lost, "r2": not lost,
        "added_measured_s": med(added), "added_cloud_run_s": med(cloud),
        "latency_gate_value_s": gate_value, "expected_rerank_s_max": max_rerank,
        "latency_ok": latency_ok,
        "eligible": all_parts >= R1_MIN and not lost and latency_ok,
    }


def select(summaries: list[dict]) -> dict:
    eligible = [s for s in summaries if s["eligible"]]
    if not eligible:
        return {"winner": None, "reason": "no option passes R1, R2 and the latency gate"}
    eligible.sort(key=lambda s: (-s["all_parts_in_context"], s["median_tokens_multi"],
                                 s["uses_llm"], s["latency_gate_value_s"]))
    return {"winner": eligible[0]["option"], "ranking": [s["option"] for s in eligible]}


def llm_splitter(args, questions: list):
    """A2: flash-lite sub-questions, cached; returns (decomposer, seconds per question, ledger)."""
    from benchmark.v3.generation import llm as L
    from benchmark.v3.generation.run import api_key, parse_prices

    prices = parse_prices(None)
    cache = L.Cache()
    p_in, p_out = prices[DECOMPOSE_MODEL]
    new = [q for q in questions if cache.get(L.cache_key(
        DECOMPOSE_MODEL, "decompose", 0, DECOMPOSE_TEMPLATE.format(question=q["question"]),
        DECOMPOSE_CONFIG)) is None]
    est = len(new) * (300 * p_in + 600 * p_out) / 1e6
    print(f"[phase5b] A2: {len(questions)} triggered questions, {len(new)} new calls; "
          f"estimated ${est:.4f} worst case (cap ${args.max_usd:.2f})", flush=True)
    if est > args.max_usd:
        raise SystemExit("the estimate is over --max-usd; nothing was called")
    key = api_key()
    llm = L.CachedLLM(L.gemini_backend(key) if key else None, cache, max_usd=args.max_usd,
                      rpm=args.rpm, prices=prices,
                      estimate_usd=lambda m: (300 * p_in + 600 * p_out) / 1e6)
    parts, seconds = {}, {}
    for q in questions:
        reply = llm(DECOMPOSE_MODEL, "decompose", DECOMPOSE_TEMPLATE.format(question=q["question"]),
                    config=DECOMPOSE_CONFIG)
        parts[q["question"]] = parse_parts(reply.text, q["question"])
        seconds[q["id"]] = reply.seconds
    return (lambda question: parts.get(question, [question])), seconds, llm.ledger.summary()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive")
    parser.add_argument("--store")
    parser.add_argument("--llm-split", action="store_true", help="also measure A2 (needs a key)")
    parser.add_argument("--max-usd", type=float, default=0.05)
    parser.add_argument("--rpm", type=float, default=10.0)
    parser.add_argument("--out", default=RESULTS_PATH)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    started = time.time()
    setup = Q.load(args.archive, args.store)
    from src.query_understanding import is_multi_part

    multi = [q["id"] for q in setup.queries
             if q["qtype"] != "unanswerable" and setup.resolved[q["id"]].n_parts >= 2]
    triggered_q = [q for q in setup.queries if is_multi_part(q["question"])]
    scope = {q["id"]: q for q in setup.queries
             if q["id"] in multi or is_multi_part(q["question"])}
    others = [i for i in scope if i not in multi and scope[i]["qtype"] != "unanswerable"]
    questions = list(scope.values())
    print(f"[phase5b] scope: {len(multi)} multi-part + {len(others)} other triggered", flush=True)

    base = setup.on.model_copy(update={"multi_part_mode": "off"})
    today = measure(setup, base, questions)
    pairs = sum(r["pairs"] for r in today.values())
    per_pair = (sum(r["rerank_seconds"] for r in today.values()) / pairs) if pairs else 0.0
    rows = {"today": today}
    summaries = []
    for name, cfg in OPTIONS.items():
        rows[name] = measure(setup, setup.on.model_copy(update=cfg), questions)
        summaries.append(summarise(name, rows[name], today, multi, others, per_pair, False))
        print(f"[phase5b] {name}: {summaries[-1]['all_parts_in_context']}/15", flush=True)
    ledger = None
    if args.llm_split:
        decomposer, llm_s, ledger = llm_splitter(args, triggered_q)
        for name, cfg in LLM_OPTIONS.items():
            r = setup.on.model_copy(update={**cfg, "decomposer": decomposer})
            rows[name] = measure(setup, r, questions)
            summaries.append(summarise(name, rows[name], today, multi, others, per_pair, True,
                                       llm_s))
            print(f"[phase5b] {name}: {summaries[-1]['all_parts_in_context']}/15", flush=True)

    # Untriggered questions are unchanged by construction; checked on every option.
    untouched = [q for q in setup.queries if q["id"] not in scope]
    moved = {}
    for name, cfg in OPTIONS.items():
        r = setup.on.model_copy(update=cfg)
        diff = [q["id"] for q in untouched
                if [d.page_content for d in r.invoke(q["question"])]
                != [d.page_content for d in base.invoke(q["question"])]]
        if diff:
            moved[name] = diff

    report = {
        "scored_split": "dev", "store": os.path.basename(setup.chroma_dir),
        "fingerprint": Q.fingerprint(),
        "multi_part": multi, "other_triggered": others,
        "today": {"all_parts_in_context": sum(today[i]["all_parts"] for i in multi),
                  "candidate_recall_mean": round(statistics.mean(
                      today[i]["candidate_recall"] for i in multi), 4),
                  "median_tokens_multi": statistics.median(today[i]["tokens"] for i in multi)},
        "sandbox_rerank_s_per_pair": round(per_pair, 5),
        "cloud_run_s_per_pair": CLOUD_RUN_S_PER_PAIR,
        "options": summaries, "selection": select(summaries),
        "untriggered_changed": moved, "per_question": rows,
        "decompose_ledger": ledger, "seconds": round(time.time() - started, 1),
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
        handle.write("\n")
    print_summary(report)
    print(f"written: {os.path.relpath(args.out, PROJECT_ROOT)}")
    return 0


def print_summary(r: dict) -> None:
    t = r["today"]
    print(f"\ntoday: {t['all_parts_in_context']}/15 all parts in context, candidate recall "
          f"{t['candidate_recall_mean']:.3f}, median tokens {t['median_tokens_multi']}; "
          f"sandbox rerank {r['sandbox_rerank_s_per_pair'] * 1000:.1f} ms/pair")
    print("option  all-parts  cand.recall  tokens  added(meas)  added(CloudRun)  rerank@CR  R2  ok")
    for s in r["options"]:
        print(f"{s['option']:7s} {s['all_parts_in_context']:3d}/{s['of']}    "
              f"{s['candidate_recall_mean']:.3f}       {s['median_tokens_multi']:6.0f}  "
              f"{s['added_measured_s']:+.3f}       {s['added_cloud_run_s']:+.3f}          "
              f"{s['expected_rerank_s_max']:.2f}     {'ok' if s['r2'] else s['r2_lost']}  "
              f"{'ELIGIBLE' if s['eligible'] else '-'}")
    print(f"untriggered questions changed: {r['untriggered_changed'] or 'none'}")
    print(f"SELECTION: {r['selection']}")


if __name__ == "__main__":
    sys.exit(main())
