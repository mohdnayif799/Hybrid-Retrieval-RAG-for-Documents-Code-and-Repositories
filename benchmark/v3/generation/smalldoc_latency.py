"""
The small-document mode re-test (pre-registered in docs/DECISIONS.md,
"small-document mode re-test"), on the fixed harness.

    python -m benchmark.v3.generation.smalldoc_latency --max-usd 0.08

* S1 and S2 are re-applied to Phase 4's committed verdicts
  (results/dev_phase4.json); the answer prompt must still hash the same, or
  the run refuses. No judge calls.
* S3' re-measures latency with fresh answers: the 13 answerable
  small-document dev questions, each on its own single-document store, with
  the mode on and off, 3 repeats per arm in alternating order, after one
  uncounted warm-up pair. Latency is ``pipeline_seconds`` (chain time minus
  the harness's own waiting). Gate: median over questions of (on - off),
  each a median over repeats, at most 0.5 s, taking the larger of the laptop
  number and a Cloud Run estimate (the off arm's rerank time replaced by its
  actual pairs x 0.065 s; its other retrieval work scaled by the Cloud Run /
  laptop per-pair ratio).

Prints the cost estimate before any call. --max-usd (default 0.08) is the
re-test's cap ACROSS attempts: the spend of earlier attempts (the re-test's
fresh-sample answer calls in the cache, dated from 2026-12-01) counts against
it, and the run refuses if that plus the estimate would exceed it.

Each timed call is appended to a local progress file the moment it finishes
(benchmark/.cache/generation/smalldoc_progress_o<offset>.jsonl). A rerun with
the same --sample-offset reuses those fresh timings and makes only the
missing calls. A call that is cached but not in the progress file has lost
its timing, so the run refuses it: use a new --sample-offset.
Writes results/smalldoc_retest_dev.json (counts, timings, tokens; no text).
Holdout is never read.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time

GENERATION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(GENERATION_DIR)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.v3.generation import llm as L

RESULTS_PATH = os.path.join(GENERATION_DIR, "results", "smalldoc_retest_dev.json")
PHASE4_PATH = os.path.join(GENERATION_DIR, "results", "dev_phase4.json")
BASE_PATH = os.path.join(GENERATION_DIR, "results", "dev_typo.json")
REPEATS = 3
GATE_S = 0.5
CLOUD_RUN_S_PER_PAIR = 0.065
WARMUP_SAMPLE = 100
EXPECTED_CALLS = 13 * 2 * REPEATS + 2
TIMED_CALLS = 13 * 2 * REPEATS
ESTIMATE_MARGIN = 1.2
RETEST_SINCE = "2026-12-01"          # the re-test's own answer calls are dated from here
OUTPUT_ALLOWANCE = 150


def order(repeat: int) -> tuple[str, str]:
    """on/off first, alternating by repeat: (on, off), (off, on), (on, off)."""
    return ("on", "off") if repeat % 2 == 0 else ("off", "on")


@contextlib.contextmanager
def small_docs(arm: str):
    previous = os.environ.get("RAG_SMALL_DOCS")
    os.environ["RAG_SMALL_DOCS"] = arm
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("RAG_SMALL_DOCS", None)
        else:
            os.environ["RAG_SMALL_DOCS"] = previous


class Probe:
    """Times retrieval and counts rerank pairs inside the production chain."""

    def __init__(self):
        self.retrieval_s = 0.0
        self.rerank_s = 0.0
        self.pairs = 0

    def reset(self):
        self.retrieval_s, self.rerank_s, self.pairs = 0.0, 0.0, 0

    @contextlib.contextmanager
    def installed(self):
        from src import hybrid_retrieval as H
        from src import reranker as RR

        probe = self
        original_get = H.HybridRetriever._get_relevant_documents
        original_reranker = RR.get_reranker

        def timed_get(self_, query, **kw):
            t = time.perf_counter()
            try:
                return original_get(self_, query, **kw)
            finally:
                probe.retrieval_s += time.perf_counter() - t

        class TimedReranker:
            def __init__(self, inner):
                self.inner = inner

            def score(self, query, passages, budget_s=None):
                t = time.perf_counter()
                try:
                    return self.inner.score(query, passages, budget_s=budget_s)
                finally:
                    probe.rerank_s += time.perf_counter() - t
                    probe.pairs += len(passages)

        def timed_reranker():
            inner = original_reranker()
            return None if inner is None else TimedReranker(inner)

        H.HybridRetriever._get_relevant_documents = timed_get
        RR.get_reranker = timed_reranker
        try:
            yield self
        finally:
            H.HybridRetriever._get_relevant_documents = original_get
            RR.get_reranker = original_reranker


def retest_spend(cache: L.Cache, model: str, prices: dict) -> tuple[float, int]:
    """(USD, calls) of the re-test's own earlier answer calls in the cache."""
    usd, n = 0.0, 0
    for rec in cache.records.values():
        if (rec.get("purpose") == "answer" and rec.get("model") == model
                and int(rec.get("sample", 0)) >= 1
                and str(rec.get("created", "")) >= RETEST_SINCE):
            u = rec.get("usage") or {}
            usd += L.Usage(u.get("prompt", 0), u.get("output", 0),
                           u.get("thoughts", 0)).cost(model, prices)
            n += 1
    return usd, n


def progress_path(offset: int) -> str:
    return os.path.join(L.CACHE_DIR, f"smalldoc_progress_o{offset}.jsonl")


def load_progress(path: str) -> dict:
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    done[(row["row"], row["arm"], row["sample"])] = row
    return done


def reapply_quality(phase4: dict, base: dict, prices: dict) -> dict:
    from benchmark.v3.generation import phase4_report as P

    sd = P.small_doc(base, phase4, prices[phase4["answer_model"]])
    return {"s1": sd["s1"], "s2": sd["s2"]}


def summarise(calls: list[dict], price: tuple[float, float]) -> dict:
    """S3' and the reported numbers from the timed calls (warm-up excluded)."""
    timed = [c for c in calls if not c["warmup"]]
    off = [c for c in timed if c["arm"] == "off"]
    pairs = sum(c["pairs"] for c in off)
    laptop_per_pair = (sum(c["rerank_s"] for c in off) / pairs) if pairs else 0.0
    scale = CLOUD_RUN_S_PER_PAIR / laptop_per_pair if laptop_per_pair > 0 else 1.0

    def cloud(c):
        if c["arm"] == "on":
            return c["pipeline_s"]
        other = max(0.0, c["retrieval_s"] - c["rerank_s"])
        return (c["pipeline_s"] - c["retrieval_s"]           # model and assembly
                + c["pairs"] * CLOUD_RUN_S_PER_PAIR + other * scale)

    def usd(c):
        p_in, p_out = price
        return (c["prompt_tokens"] * p_in + (c["output_tokens"] + c["thought_tokens"]) * p_out) / 1e6

    per_q, diffs_laptop, diffs_cloud, faster = {}, [], [], 0
    for qid in sorted({c["row"] for c in timed}):
        rows = {arm: [c for c in timed if c["row"] == qid and c["arm"] == arm] for arm in ("on", "off")}
        med = {arm: statistics.median(c["pipeline_s"] for c in rows[arm]) for arm in rows}
        med_cloud = {arm: statistics.median(cloud(c) for c in rows[arm]) for arm in rows}
        diffs_laptop.append(med["on"] - med["off"])
        diffs_cloud.append(med_cloud["on"] - med_cloud["off"])
        faster += sum(a["pipeline_s"] < b["pipeline_s"] for a, b in zip(rows["on"], rows["off"]))
        per_q[qid] = {
            "on_s": round(med["on"], 3), "off_s": round(med["off"], 3),
            "on_cloud_s": round(med_cloud["on"], 3), "off_cloud_s": round(med_cloud["off"], 3),
            "on_model_s": round(statistics.median(c["llm_s"] for c in rows["on"]), 3),
            "off_model_s": round(statistics.median(c["llm_s"] for c in rows["off"]), 3),
            "on_prompt_tokens": statistics.median(c["prompt_tokens"] for c in rows["on"]),
            "off_prompt_tokens": statistics.median(c["prompt_tokens"] for c in rows["off"]),
            "on_usd": round(statistics.median(usd(c) for c in rows["on"]), 6),
            "off_usd": round(statistics.median(usd(c) for c in rows["off"]), 6),
            "off_pairs": statistics.median(c["pairs"] for c in rows["off"]),
        }

    def m(key):
        return round(statistics.median(v[key] for v in per_q.values()), 6) if per_q else None

    laptop = round(statistics.median(diffs_laptop), 3) if diffs_laptop else None
    cloud_d = round(statistics.median(diffs_cloud), 3) if diffs_cloud else None
    gate = None if laptop is None else max(laptop, cloud_d)
    return {
        "questions": len(per_q), "timed_calls": len(timed),
        "median_diff_laptop_s": laptop, "median_diff_cloud_run_s": cloud_d,
        "gate_value_s": gate, "pass": gate is not None and gate <= GATE_S,
        "laptop_rerank_s_per_pair": round(laptop_per_pair, 5),
        "share_on_faster": round(faster / max(1, len(timed) // 2), 3),
        "medians": {k: m(k) for k in ("on_s", "off_s", "on_cloud_s", "off_cloud_s", "on_model_s",
                                      "off_model_s", "on_prompt_tokens", "off_prompt_tokens",
                                      "on_usd", "off_usd")},
        "per_question": per_q,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-usd", type=float, default=0.08)
    parser.add_argument("--max-total-usd", type=float, default=2.00)
    parser.add_argument("--rpm", type=float, default=10.0)
    parser.add_argument("--archive")
    parser.add_argument("--out", default=RESULTS_PATH)
    parser.add_argument("--sample-offset", type=int, default=0,
                        help="after an interrupted run: shift the sample numbers so every "
                             "timed call is fresh again (cached answers carry no timing)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    from benchmark.v3 import dataset as D
    from benchmark.v3 import freeze
    from benchmark.v3 import gold as G
    from benchmark.v3.corpus import load_corpus
    from benchmark.v3.generation import run as R
    from benchmark.v3.generation import small_docs as SD
    from src.context_builder import WHOLE_DOCUMENT, estimate_tokens, whole_documents

    with open(PHASE4_PATH, encoding="utf-8") as handle:
        phase4 = json.load(handle)
    with open(BASE_PATH, encoding="utf-8") as handle:
        base = json.load(handle)
    if R.answer_prompt_hash() != phase4["answer_prompt_sha256"]:
        raise SystemExit("the answer prompt changed since Phase 4: S1/S2 cannot be reused")
    prices = R.parse_prices(None)
    quality = reapply_quality(phase4, base, prices)

    freeze.verify()
    splits = freeze.load_split_assignments()
    chunks, parents, _ = load_corpus(args.archive)
    queries = [q for q in D.load()["queries"] if splits[q["id"]] == "dev"]
    rows = [(rid, q, key) for rid, q, key in SD.plan(queries, parents)
            if q["qtype"] != "unanswerable"]
    if len(rows) != 13:
        raise SystemExit(f"expected 13 answerable small-document questions, found {len(rows)}")
    stores = SD.prepare_small_stores(chunks, PROJECT_ROOT)
    R.require_reranker()

    doc_tokens = {key: sum(estimate_tokens(p.page_content) for p in whole_documents(
        [c for c in chunks if G.chunk_file(c) == name])) for key, name in SD.SMALL_DOCS.items()}
    p_in, p_out = prices[R.ANSWER_MODEL]
    # Worst case per call, from Phase 4's measurements on these 13 questions:
    # at most 95 output tokens (allowance 150, no thinking), at most 1,282
    # prompt tokens with retrieval (allowance 1,500), whole documents + 600.
    per_call = {key: ((tok + 600) * p_in + OUTPUT_ALLOWANCE * p_out) / 1e6
                for key, tok in doc_tokens.items()}
    off_call = (1500 * p_in + OUTPUT_ALLOWANCE * p_out) / 1e6
    cache = L.Cache()
    spent_before, earlier_calls = retest_spend(cache, R.ANSWER_MODEL, prices)
    prog_path = progress_path(args.sample_offset)
    done = load_progress(prog_path)
    remaining = TIMED_CALLS - len(done) + 2                      # + the warm-up pair
    if earlier_calls >= 10:
        # Calibrated on the re-test's own real calls (no thinking, short
        # answers: the cost per call is stable), with a 1.2x margin. The hard
        # limit is the CachedLLM cap below: cap minus the earlier spend, so no
        # call can take the re-test's total over --max-usd.
        est = remaining * (spent_before / earlier_calls) * ESTIMATE_MARGIN
        basis = f"from {earlier_calls} earlier re-test calls x {ESTIMATE_MARGIN}"
    else:
        worst = (sum(REPEATS * (per_call[key] + off_call) for _, _, key in rows)
                 + per_call["pdf"] + off_call)
        est = worst * remaining / EXPECTED_CALLS
        basis = "worst case"
    print(f"[smalldoc] {remaining} answer calls to make ({len(done)} of {TIMED_CALLS} timed calls "
          f"already recorded), no judge calls; estimated ${est:.4f} ({basis}); earlier "
          f"re-test attempts spent ${spent_before:.4f}; re-test cap ${args.max_usd:.2f}",
          flush=True)
    if spent_before + est > args.max_usd:
        raise SystemExit("earlier spend plus the estimate is over the re-test cap; nothing "
                         "was called")
    key = R.api_key()
    llm = L.CachedLLM(L.gemini_backend(key) if key else None, cache,
                      max_usd=max(0.0, args.max_usd - spent_before),
                      rpm=args.rpm, prices=prices, estimate_usd=lambda m: max(per_call.values()),
                      max_total_usd=args.max_total_usd)
    ctx = R.Context(llm=llm, chroma_dir=stores["pdf"], parents=parents,
                    answer_model=R.ANSWER_MODEL, template="")
    probe = Probe()
    calls: list[dict] = []
    started = time.time()

    def ask(row_id, q, key, arm, sample, warmup):
        if not warmup and (row_id, arm, sample) in done:
            calls.append(done[(row_id, arm, sample)])         # timed fresh, in an earlier run
            return
        ctx.chroma_dir = stores[key]
        probe.reset()
        with small_docs(arm):
            a = R.answer_question(ctx, q, sample=sample)
        whole = bool(a["docs"]) and all(d.metadata.get("retrieval") == WHOLE_DOCUMENT
                                        for d in a["docs"])
        if (arm == "on") != whole:
            raise SystemExit(f"{row_id}: the {arm} arm took the wrong route")
        s = a["stats"]
        if s["calls"] != 1 or (s["cached"] and not warmup):
            raise SystemExit(f"{row_id}: expected one fresh answer call, got {s['calls']} "
                             f"(cached={s['cached']}). A cached answer has no fresh timing and "
                             "no recorded one: rerun with a new --sample-offset (10, 20, ...)")
        row = {"row": row_id, "arm": arm, "warmup": warmup, "sample": sample,
                      "pipeline_s": s["pipeline_seconds"], "llm_s": s["llm_seconds"],
                      "wait_s": s["wait_seconds"], "retrieval_s": round(probe.retrieval_s, 4),
                      "rerank_s": round(probe.rerank_s, 4), "pairs": probe.pairs,
                      "prompt_tokens": s["prompt_tokens"], "output_tokens": s["output_tokens"],
                      "thought_tokens": s["thought_tokens"]}
        calls.append(row)
        if not warmup:
            os.makedirs(os.path.dirname(prog_path), exist_ok=True)
            with open(prog_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")

    try:
        with probe.installed():
            first_id, first_q, first_key = rows[0]
            for arm in ("on", "off"):                       # warm-up, not counted
                ask(first_id, first_q, first_key, arm, WARMUP_SAMPLE + args.sample_offset, True)
            for i, (row_id, q, key) in enumerate(rows):
                for r in range(REPEATS):
                    for arm in order(r):
                        ask(row_id, q, key, arm, r + 1 + args.sample_offset, False)
                print(f"[smalldoc] {i + 1}/13 {row_id} done", flush=True)
    except L.SpendCapReached as exc:
        print(f"\nSTOPPED: {exc}. Timed calls are saved; rerunning the same command "
              "resumes from where it stopped.")
        return 2
    except L.CallFailed as exc:
        print(f"\nSTOPPED: {exc}. Timed calls are saved; rerunning the same command "
              "resumes from where it stopped.")
        return 3

    s3 = summarise(calls, prices[R.ANSWER_MODEL])
    ledger = llm.ledger.summary()
    timed = [c for c in calls if not c["warmup"]]
    total_spend = spent_before + ledger["new_usd"]
    guard = {"timed_calls": len(timed), "expected_timed_calls": TIMED_CALLS,
             "new_calls_this_run": ledger["new_calls"], "resumed_from_progress": len(done),
             "retest_spend_usd": round(total_spend, 5),
             "pass": len(timed) == TIMED_CALLS and total_spend <= args.max_usd}
    report = {"split": "dev", "answer_prompt_sha256": phase4["answer_prompt_sha256"],
              "small_doc_tokens_limit": __import__("src.context_builder", fromlist=["x"]).SMALL_DOC_TOKENS,
              "doc_tokens": doc_tokens, "quality_from_phase4": quality, "s3": s3,
              "guard": guard, "decision": {
                  "small_document_mode": "ships (on by default)"
                  if quality["s1"]["pass"] and quality["s2"]["pass"] and s3["pass"]
                  else "stays off"},
              "calls": calls, "ledger": ledger, "seconds": round(time.time() - started, 1)}
    R.write_json(args.out, report)
    print_report(report)
    print(f"\nwritten: {os.path.relpath(args.out, PROJECT_ROOT)}")
    return 0


def print_report(r: dict) -> None:
    q, s3, g = r["quality_from_phase4"], r["s3"], r["guard"]
    print(f"\nS1 (Phase 4 verdicts): correct {q['s1']['correct_yes']}/{q['s1']['answerable']}, "
          f"grounded {q['s1']['grounded']} -> {'PASS' if q['s1']['pass'] else 'FAIL'}")
    print(f"S2 (Phase 4 verdicts): refused {q['s2']['refused']}/{q['s2']['checks']} -> "
          f"{'PASS' if q['s2']['pass'] else 'FAIL'}")
    m = s3["medians"]
    print(f"S3': median on - off: laptop {s3['median_diff_laptop_s']:+.3f} s, Cloud Run estimate "
          f"{s3['median_diff_cloud_run_s']:+.3f} s -> gate {s3['gate_value_s']:+.3f} s "
          f"(max {GATE_S}) -> {'PASS' if s3['pass'] else 'FAIL'}")
    print(f"     medians: on {m['on_s']} s / off {m['off_s']} s (laptop); on {m['on_cloud_s']} s / "
          f"off {m['off_cloud_s']} s (Cloud Run est.); model time on {m['on_model_s']} s / off "
          f"{m['off_model_s']} s; on faster in {s3['share_on_faster']:.0%} of repeats")
    print(f"     prompt tokens on {m['on_prompt_tokens']} / off {m['off_prompt_tokens']}; answer "
          f"cost on ${m['on_usd']} / off ${m['off_usd']} per question (medians); laptop rerank "
          f"{s3['laptop_rerank_s_per_pair'] * 1000:.1f} ms/pair")
    print(f"guard: {g['timed_calls']} timed calls (expected {g['expected_timed_calls']}; "
          f"{g['resumed_from_progress']} resumed, {g['new_calls_this_run']} new this run); "
          f"re-test spend ${g['retest_spend_usd']:.4f} in all -> {'PASS' if g['pass'] else 'FAIL'}")
    print(f"DECISION: small-document mode {r['decision']['small_document_mode']}")


if __name__ == "__main__":
    sys.exit(main())
