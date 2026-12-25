"""
v4 Phase 6: the holdout's second and final look, generation side
(pre-registered in docs/DECISIONS.md, "v4 Phase 6").

    python -m benchmark.v3.generation.phase6 --final-look --max-usd 0.32

Two arms on the 54 holdout questions, same store, same judge:
* baseline: the pre-v4 configuration: the Phase 2 answer prompt (verified
  against dev.json's hash), typo correction, list context, small-document
  mode and multi-part modes all off;
* final: production as it is (verified against dev_phase4.json's prompt hash).

Reports, with no text: correct / grounded / wrongly refused / unanswerable
refused per arm with bootstrap CIs, final - baseline paired CIs overall and
per question type, flips, the deterministic length and completeness report
(Phase 5's rule), and the dev-vs-holdout gap for each headline number.
Every call is cached, so rerunning resumes for free. Prints the estimate
before any call and stops at --max-usd. Writes results/holdout_phase6.json.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import statistics
import sys
import time

GENERATION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(GENERATION_DIR)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.v3.generation import llm as L

RESULTS_DIR = os.path.join(GENERATION_DIR, "results")
OUT_PATH = os.path.join(RESULTS_DIR, "holdout_phase6.json")
JUDGE_MODEL = "gemini-3.7-flash"
ARMS = ("baseline", "final")
BASELINE_ENV = {"RAG_TYPO_CORRECTION": "off", "RAG_LIST_CONTEXT": "off",
                "RAG_SMALL_DOCS": "off", "RAG_MULTI_PART": "off"}
# Phase 5's deterministic length rule (docs/DECISIONS.md, v4 Phase 5).
TOO_LONG = {"fact": 120, "explain": 250, "list": 400, "summary": 400}
TOO_SHORT = {"explain": 15, "list": 15, "summary": 15}
_MARKED = re.compile(r"^\s*(?:[-*•▪◦‣]|\(?\d{1,3}[.)])\s+\S")
SCORE = {"yes": 1.0, "partial": 0.5, "no": 0.0}


@contextlib.contextmanager
def arm_config(arm: str):
    """Environment switches and answer prompt for one arm; restored afterwards."""
    from benchmark.v3.generation import answer_features as AF
    from src import rag_chain

    saved_env = {k: os.environ.get(k) for k in BASELINE_ENV}
    saved_template = rag_chain._QA_TEMPLATE
    try:
        for k in BASELINE_ENV:
            os.environ.pop(k, None)
        if arm == "baseline":
            os.environ.update(BASELINE_ENV)
            rag_chain._QA_TEMPLATE = AF.TEMPLATES["baseline"]
        yield
    finally:
        rag_chain._QA_TEMPLATE = saved_template
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def verify_prompts() -> dict:
    """Each arm's answer prompt must be the one its dev reference was scored with."""
    from benchmark.v3.generation import answer_features as AF
    from src import rag_chain

    hashes = {"baseline": AF.prompt_hash(AF.TEMPLATES["baseline"]),
              "final": AF.prompt_hash(rag_chain._QA_TEMPLATE)}
    for arm, ref in (("baseline", "dev.json"), ("final", "dev_phase4.json")):
        with open(os.path.join(RESULTS_DIR, ref), encoding="utf-8") as handle:
            expected = json.load(handle)["answer_prompt_sha256"]
        if hashes[arm] != expected:
            raise SystemExit(f"the {arm} arm's answer prompt does not match {ref}")
    return hashes


def length_flag(intent: str, words: int, refused: bool) -> str | None:
    if refused:
        return None
    if words > TOO_LONG.get(intent, 10**9):
        return "too_long"
    if words < TOO_SHORT.get(intent, 0):
        return "too_short"
    return None


def gold_marked_items(q: dict, parents: dict, G) -> int:
    text = "\n".join(G.parent_slice(parents, s) for s in G.resolve_gold(q, parents))
    return sum(1 for line in text.splitlines() if _MARKED.match(line))


def paired(rows: dict, ids: list, fn, seed: int = 20261123) -> dict | None:
    from benchmark.v3 import stats as S

    pairs = [(fn(rows["final"][i]), fn(rows["baseline"][i])) for i in ids]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pairs:
        return None
    idx = S.resample_matrix(len(pairs), 10_000, seed)
    return S.paired_diff_ci([a for a, _ in pairs], [b for _, b in pairs], idx)


def _ok(v):
    return bool(v) and "error" not in v


def compare(rows: dict, qtypes: dict) -> dict:
    ids = sorted(rows["final"])
    answerable = [i for i in ids if qtypes[i] != "unanswerable"]
    unanswerable = [i for i in ids if qtypes[i] == "unanswerable"]

    def verdict(r):
        return r["verdict"] if _ok(r["verdict"]) else None

    def correct_score(r):
        v = verdict(r)
        return None if v is None else SCORE.get(v["correct"], 0.0)

    def correct_yes(r):
        v = verdict(r)
        return None if v is None else float(v["correct"] == "yes")

    def wrongly_refused(r):
        v = verdict(r)
        return None if v is None else float(bool(v.get("wrongly_refused")))

    def grounded(r):
        v = verdict(r)
        return None if v is None or v.get("grounded") == "na" else float(v["grounded"] == "yes")

    out = {"overall": {
        "correct_score": paired(rows, answerable, correct_score),
        "correct_yes": paired(rows, answerable, correct_yes),
        "wrongly_refused": paired(rows, answerable, wrongly_refused),
        "grounded_yes": paired(rows, ids, grounded)}}
    out["unanswerable_refused"] = {
        arm: sum(1 for i in unanswerable if _ok(rows[arm][i]["verdict"])
                 and rows[arm][i]["verdict"].get("refusal_correct") == "yes")
        for arm in ARMS} | {"n": len(unanswerable)}
    out["by_qtype"] = {}
    for t in sorted({qtypes[i] for i in answerable}):
        sel = [i for i in answerable if qtypes[i] == t]
        out["by_qtype"][t] = {"n": len(sel), "correct_score": paired(rows, sel, correct_score),
                              "correct_yes": {arm: sum(correct_yes(rows[arm][i]) or 0 for i in sel)
                                              for arm in ARMS}}
    flips = {"correct_up": [], "correct_down": [], "refused_to_answered": [],
             "answered_to_refused": [], "grounded_yes_to_no": []}
    for i in answerable:
        b, f = verdict(rows["baseline"][i]), verdict(rows["final"][i])
        if b is None or f is None:
            continue
        if SCORE.get(f["correct"], 0) > SCORE.get(b["correct"], 0):
            flips["correct_up"].append(i)
        elif SCORE.get(f["correct"], 0) < SCORE.get(b["correct"], 0):
            flips["correct_down"].append(i)
        if b.get("wrongly_refused") and not f.get("wrongly_refused"):
            flips["refused_to_answered"].append(i)
        if f.get("wrongly_refused") and not b.get("wrongly_refused"):
            flips["answered_to_refused"].append(i)
        if b.get("grounded") == "yes" and f.get("grounded") == "no":
            flips["grounded_yes_to_no"].append(i)
    out["flips"] = flips
    return out


def length_report(rows: dict, qtypes: dict, intents: dict, gold_items: dict) -> dict:
    out = {}
    for arm in ARMS:
        r = rows[arm]
        answered = [i for i in r if _ok(r[i]["verdict"]) and r[i]["verdict"].get("refused") != "yes"]

        def med(sel, r=r):
            w = [r[i]["words"] for i in sel]
            return statistics.median(w) if w else None
        out[arm] = {
            "answered": len(answered),
            "median_words": med(answered),
            "by_intent": {k: {"n": len(s), "median_words": med(s)} for k in ("fact", "list", "explain", "summary")
                          if (s := [i for i in answered if intents[i] == k])},
            "by_qtype": {t: {"n": len(s), "median_words": med(s)} for t in sorted(set(qtypes.values()))
                         if (s := [i for i in answered if qtypes[i] == t])},
            "flags": {i: r[i]["length_flag"] for i in sorted(r) if r[i]["length_flag"]},
            "list_items": {i: {"answer_items": r[i]["items"]["items"],
                               "gold_supported": r[i]["items"]["gold"],
                               "invented": r[i]["items"]["no_chunk"],
                               "gold_marked_items": gold_items[i]}
                           for i in sorted(gold_items) if r[i].get("items")},
        }
    return out


def headline(agg: dict) -> dict:
    m = agg["all"]["metrics"]
    return {k: round(m[k]["mean"], 4) for k in ("correct_yes", "correct_score", "grounded_yes",
                                                "wrongly_refused", "refusal_correct") if k in m}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final-look", action="store_true",
                        help="required: this scores holdout, which is done once")
    parser.add_argument("--max-usd", type=float, default=0.32)
    parser.add_argument("--max-total-usd", type=float, default=2.00)
    parser.add_argument("--rpm", type=float, default=10.0)
    parser.add_argument("--archive")
    parser.add_argument("--store")
    parser.add_argument("--out", default=OUT_PATH)
    args = parser.parse_args(argv)
    if not args.final_look:
        raise SystemExit("refusing: this scores holdout (its final look). Pass --final-look.")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    from benchmark.v3 import dataset as D
    from benchmark.v3 import freeze
    from benchmark.v3 import gold as G
    from benchmark.v3.corpus import load_corpus
    from benchmark.v3.generation import answer_features as AF
    from benchmark.v3.generation import judge as J
    from benchmark.v3.generation import run as R
    from src.hybrid_retrieval import chunk_key
    from src.query_understanding import detect_intent

    manifest = freeze.verify()
    judge_sha = J.verify_judge()
    prompt_hashes = verify_prompts()
    splits = freeze.load_split_assignments()
    prices = R.parse_prices(None)
    chunks, parents, _ = load_corpus(args.archive)
    queries = [q for q in D.load()["queries"] if splits[q["id"]] == "holdout"]
    if len(queries) != 54:
        raise SystemExit(f"expected 54 holdout questions, found {len(queries)}")
    chroma_dir = R.prepare_store(chunks, args.store)
    R.require_reranker()

    # Estimate before any call, calibrated on dev's ledgers (about $0.00055 per
    # answer and $0.0020 per judgement), with 10% for judge retries.
    cache = L.Cache()
    per_q = 0.00055 + 0.0020
    est = len(queries) * len(ARMS) * per_q * 1.1
    print(f"[phase6] holdout: {len(queries)} questions x {len(ARMS)} arms, answers and "
          f"judgements; estimated ${est:.3f} (cap ${args.max_usd:.2f}); eval spend so far "
          f"${cache.total_usd(prices):.4f} of ${args.max_total_usd:.2f}", flush=True)
    if est > args.max_usd:
        raise SystemExit("the estimate is over --max-usd; nothing was called")
    key = R.api_key()
    j_in, j_out = prices[JUDGE_MODEL]
    llm = L.CachedLLM(L.gemini_backend(key) if key else None, cache, max_usd=args.max_usd,
                      rpm=args.rpm, prices=prices,
                      estimate_usd=lambda m: (6000 * j_in + 600 * j_out) / 1e6,
                      max_total_usd=args.max_total_usd)
    resolved, _ = D.resolve_all(queries, chunks, parents, G.NearDuplicates(chunks))
    ctx = R.Context(llm=llm, chroma_dir=chroma_dir, parents=parents,
                    answer_model=R.ANSWER_MODEL, template=J.load_template(),
                    gold_index={k: (r.expanded, r.n_parts) for k, r in resolved.items()},
                    positions={chunk_key(c): i for i, c in enumerate(chunks)})
    qtypes = {q["id"]: q["qtype"] for q in queries}
    intents = {q["id"]: detect_intent(q["question"]) for q in queries}
    gold_items = {q["id"]: gold_marked_items(q, parents, G) for q in queries
                  if q["qtype"] == "list_all"}
    rows: dict = {arm: {} for arm in ARMS}
    started = time.time()
    try:
        for n, q in enumerate(sorted(queries, key=lambda q: q["id"]), 1):
            for arm in ARMS:
                with arm_config(arm):
                    a = R.answer_question(ctx, q)
                verdict = R.judge_answer(ctx, q, a["answer"], a["context_texts"], JUDGE_MODEL)
                words = J.word_count(a["answer"])
                refused = _ok(verdict) and verdict.get("refused") == "yes"
                row = {"qtype": q["qtype"], "domain": q["domain"],
                       "query_shape": R.query_shape(q["question"]),
                       "gold_context": R.gold_in_context(ctx, q, a["docs"]),
                       "answer_stats": a["stats"], "verdict": verdict, "words": words,
                       "intent": intents[q["id"]],
                       "length_flag": length_flag(intents[q["id"]], words, refused)}
                if q["id"] in gold_items:
                    expanded = ctx.gold_index[q["id"]][0]
                    flags = [ctx.positions.get(chunk_key(d)) in expanded for d in a["docs"]]
                    row["items"] = AF.item_support(a["answer"], a["docs"], flags)
                rows[arm][q["id"]] = row
            print(f"[phase6] {n}/{len(queries)} {q['id']} done", flush=True)
    except L.SpendCapReached as exc:
        print(f"\nSTOPPED: {exc}. Finished calls are cached; rerunning the same command "
              "resumes for free.")
        return 2
    except L.CallFailed as exc:
        print(f"\nSTOPPED: {exc}. Finished calls are cached; rerunning the same command "
              "resumes for free.")
        return 3

    aggregates = {arm: R.aggregate({i: {**r, "verdict": r["verdict"]} for i, r in rows[arm].items()})
                  for arm in ARMS}
    dev = {}
    for arm, ref in (("baseline", "dev.json"), ("final", "dev_phase4.json")):
        with open(os.path.join(RESULTS_DIR, ref), encoding="utf-8") as handle:
            dev[arm] = headline(json.load(handle)["aggregates"])
    hold = {arm: headline(aggregates[arm]) for arm in ARMS}
    gap = {arm: {k: round(hold[arm][k] - dev[arm][k], 4) for k in hold[arm] if k in dev[arm]}
           for arm in ARMS}
    report = {
        "split": "holdout", "final_look": True, "manifest_sha256": manifest["manifest_sha256"],
        "judge_model": JUDGE_MODEL, "judge_version": J.JUDGE_VERSION,
        "judge_prompt_sha256": judge_sha, "answer_prompt_sha256": prompt_hashes,
        "answer_model": R.ANSWER_MODEL, "baseline_env": BASELINE_ENV,
        "fingerprint": __import__("benchmark.v3.evaluate", fromlist=["x"]).fingerprint(),
        "aggregates": aggregates, "comparison": compare(rows, qtypes),
        "length": length_report(rows, qtypes, intents, gold_items),
        "headline": {"holdout": hold, "dev": dev, "holdout_minus_dev": gap},
        "per_question": rows, "ledger": llm.ledger.summary(),
        "seconds": round(time.time() - started, 1),
    }
    R.write_json(args.out, report)
    print_report(report)
    print(f"\nwritten: {os.path.relpath(args.out, PROJECT_ROOT)}")
    return 0


def _ci(d):
    return "n/a" if not d else f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"


def print_report(r: dict) -> None:
    h, c = r["headline"], r["comparison"]
    print("\nHOLDOUT (54 questions; judge gemini-3.7-flash, an AI; holdout's final look)")
    print("metric            baseline  final   | dev baseline  dev final | holdout-dev (base, final)")
    for k in ("correct_yes", "correct_score", "grounded_yes", "wrongly_refused", "refusal_correct"):
        hb, hf = h["holdout"]["baseline"].get(k), h["holdout"]["final"].get(k)
        db, df = h["dev"]["baseline"].get(k), h["dev"]["final"].get(k)
        gb, gf = h["holdout_minus_dev"]["baseline"].get(k), h["holdout_minus_dev"]["final"].get(k)
        print(f"{k:17s} {hb!s:8s}  {hf!s:7s} | {db!s:12s}  {df!s:9s} | {gb!s}, {gf!s}")
    o = c["overall"]
    print(f"\nfinal - baseline (paired 95% CI): correct score {_ci(o['correct_score'])}; correct yes "
          f"{_ci(o['correct_yes'])}; wrongly refused {_ci(o['wrongly_refused'])}; grounded "
          f"{_ci(o['grounded_yes'])}")
    u = c["unanswerable_refused"]
    print(f"unanswerable refused: baseline {u['baseline']}/{u['n']}, final {u['final']}/{u['n']}")
    for t, v in c["by_qtype"].items():
        print(f"  {t:17s} n={v['n']:2d} correct yes {v['correct_yes']['baseline']:.0f} -> "
              f"{v['correct_yes']['final']:.0f}; score {_ci(v['correct_score'])}")
    print(f"flips: {c['flips']}")
    for arm in ARMS:
        lr = r["length"][arm]
        print(f"length [{arm}]: median {lr['median_words']} words; flags {lr['flags'] or 'none'}; "
              f"list items {lr['list_items']}")
    led = r["ledger"]
    print(f"spend: ${led['new_usd']:.4f} ({led['new_calls']} new calls, {led['cached_calls']} cached)")


if __name__ == "__main__":
    sys.exit(main())
