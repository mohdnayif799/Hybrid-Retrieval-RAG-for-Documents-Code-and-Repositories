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

Prints the cost estimate before any call and refuses above --max-usd.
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
    est = sum(REPEATS * (per_call[key] + off_call) for _, _, key in rows) + per_call["pdf"] + off_call
    print(f"[smalldoc] {EXPECTED_CALLS} fresh answer calls (13 questions x 2 arms x {REPEATS} "
          f"+ 2 warm-up), no judge calls; estimated ${est:.4f} worst case "
          f"(cap ${args.max_usd:.2f})", flush=True)
    if est > args.max_usd:
        raise SystemExit("the estimate is over --max-usd; nothing was called")
    key = R.api_key()
    llm = L.CachedLLM(L.gemini_backend(key) if key else None, L.Cache(), max_usd=args.max_usd,
                      rpm=args.rpm, prices=prices, estimate_usd=lambda m: max(per_call.values()),
                      max_total_usd=args.max_total_usd)
    ctx = R.Context(llm=llm, chroma_dir=stores["pdf"], parents=parents,
                    answer_model=R.ANSWER_MODEL, template="")
    probe = Probe()
    calls: list[dict] = []
    started = time.time()

    def ask(row_id, q, key, arm, sample, warmup):
        ctx.chroma_dir = stores[key]
        probe.reset()
        with small_docs(arm):
            a = R.answer_question(ctx, q, sample=sample)
        whole = bool(a["docs"]) and all(d.metadata.get("retrieval") == WHOLE_DOCUMENT
                                        for d in a["docs"])
        if (arm == "on") != whole:
            raise SystemExit(f"{row_id}: the {arm} arm took the wrong route")
        s = a["stats"]
        if s["calls"] != 1 or s["cached"]:
            raise SystemExit(f"{row_id}: expected one fresh answer call, got {s['calls']} "
                             f"(cached={s['cached']}). A cached answer has no fresh timing: "
                             "rerun with --sample-offset 10 (or 20, ...)")
        calls.append({"row": row_id, "arm": arm, "warmup": warmup, "sample": sample,
                      "pipeline_s": s["pipeline_seconds"], "llm_s": s["llm_seconds"],
                      "wait_s": s["wait_seconds"], "retrieval_s": round(probe.retrieval_s, 4),
                      "rerank_s": round(probe.rerank_s, 4), "pairs": probe.pairs,
                      "prompt_tokens": s["prompt_tokens"], "output_tokens": s["output_tokens"],
                      "thought_tokens": s["thought_tokens"]})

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
        print(f"\nSTOPPED: {exc}. Finished calls are cached; rerunning resumes.")
        return 2
    except L.CallFailed as exc:
        print(f"\nSTOPPED: {exc}. Finished calls are cached; rerunning resumes.")
        return 3

    s3 = summarise(calls, prices[R.ANSWER_MODEL])
    ledger = llm.ledger.summary()
    guard = {"expected_new_calls": EXPECTED_CALLS, "new_calls": ledger["new_calls"],
             "pass": ledger["new_calls"] == EXPECTED_CALLS}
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
    print(f"guard: {g['new_calls']} new answer calls (expected {g['expected_new_calls']}) -> "
          f"{'PASS' if g['pass'] else 'FAIL'}; spend ${r['ledger']['new_usd']:.4f}")
    print(f"DECISION: small-document mode {r['decision']['small_document_mode']}")


if __name__ == "__main__":
    sys.exit(main())
