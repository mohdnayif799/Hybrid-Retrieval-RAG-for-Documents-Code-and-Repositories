"""
v4 Phase 3: the LLM rewrite arm against the deterministic typo corrector (dev).

    python -m benchmark.v3.generation.rewrite_compare --estimate-only
    python -m benchmark.v3.generation.rewrite_compare --max-usd 0.30

Needs a Gemini key (.env). One flash-lite call per question asks for a
spelling-fixed, self-contained search query. The rewrite is retrieved
through production with correction off (the LLM is the alternative to the
corrector, not an addition to it). The corrector arm is retrieved on the
same machine, through the same code (benchmark/v3/query_eval.py), so the
two are scored on identical stores.

Questions, in this order (if a cap stops the run, the scoring set is done first):
* the scoring set: the 98 frozen synthetic typo variants and the 7 real
  misspelled dev questions;
* the 120 clean dev questions, to count what the rewrite changes there.

Pre-registered rule (docs/DECISIONS.md, v4 Phase 3): the rewrite "beats the
corrector by more than the noise" only if the paired 95% bootstrap interval
of the Hit@5 difference (rewrite minus corrector) on the scoring set lies
entirely above 0.

Every call is cached (benchmark/.cache/generation, gitignored), so a rerun
costs nothing. The cost estimate is printed before any call, and the run
refuses to start if the estimate is over --max-usd. Results
(results/rewrite_dev.json) hold ids, ranks, counts and booleans only: no
question, rewrite or chunk text. Holdout is never read.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

GENERATION_DIR = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.dirname(GENERATION_DIR)
PROJECT_ROOT = os.path.dirname(os.path.dirname(V3_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.v3 import query_eval as Q
from benchmark.v3 import stats as S
from benchmark.v3.generation import llm as L

RESULTS_PATH = os.path.join(GENERATION_DIR, "results", "rewrite_dev.json")
REWRITE_MODEL = "gemini-3.5-flash-lite"
# A rewrite needs no reasoning; minimal thinking keeps it cheap and fast, and
# temperature 0 keeps it repeatable. (If the model refuses the thinking
# setting, llm.py retries once without it and records that.)
REWRITE_CONFIG = {"thinking_level": "minimal", "temperature": 0.0}
MAX_TOTAL_USD = 2.00
# Worst-case tokens per call for the estimate: output plus a thinking allowance.
EST_OUTPUT_TOKENS = 60
EST_THOUGHT_TOKENS = 400

REWRITE_TEMPLATE = """You rewrite a user's question into a search query for a document retrieval system.

Rules:
1. Fix spelling mistakes and typos.
2. Make the query self-contained and specific.
3. Keep code identifiers, file names, function and class names, numbers and quoted text exactly as written.
4. Do NOT answer the question and do NOT add information that is not in it.
5. If the question is already correctly spelled and self-contained, return it exactly as written.
6. Return ONLY the query, on one line.

User's question: {question}

Search query:"""


def prompt_for(question: str) -> str:
    return REWRITE_TEMPLATE.format(question=question)


def template_sha() -> str:
    import hashlib

    return hashlib.sha256(REWRITE_TEMPLATE.encode("utf-8")).hexdigest()


def clean_rewrite(text: str, original: str) -> str:
    """First non-empty line, unquoted; the original if the reply is unusable
    (the same guard production applies to its rewrite)."""
    line = next((s.strip() for s in (text or "").splitlines() if s.strip()), "")
    line = line.strip().strip('"').strip("'").strip("`").strip()
    if not line or len(line) > 500:
        return original
    return line


def questions(setup: Q.Setup) -> tuple[list[dict], list[dict]]:
    """(scoring set, clean set) as {id, question, gold_id, kind} rows."""
    scoring = [{"id": t["id"], "question": t["question"], "gold_id": t["source_id"],
                "kind": "synthetic"} for t in setup.typo["items"]]
    scoring += [{"id": q["id"], "question": q["question"], "gold_id": q["id"],
                 "kind": "misspelled"} for q in setup.queries if q["qtype"] == "misspelled"]
    clean = [{"id": q["id"], "question": q["question"], "gold_id": q["id"], "kind": "clean",
              "answerable": q["qtype"] != "unanswerable"}
             for q in setup.queries if q["qtype"] != "misspelled"]
    return scoring, clean


def estimate(rows: list[dict], cache: L.Cache, prices: dict) -> dict:
    p_in, p_out = prices[REWRITE_MODEL]
    new = [r for r in rows if cache.get(L.cache_key(REWRITE_MODEL, "rewrite", 0,
                                                    prompt_for(r["question"]),
                                                    REWRITE_CONFIG)) is None]
    prompt_tokens = sum(len(prompt_for(r["question"])) / 4 for r in new)
    typical = (prompt_tokens * p_in + len(new) * EST_OUTPUT_TOKENS * p_out) / 1e6
    worst = typical + len(new) * EST_THOUGHT_TOKENS * p_out / 1e6
    return {"calls": len(rows), "new_calls": len(new), "cached_calls": len(rows) - len(new),
            "usd_typical": round(typical, 4), "usd_worst_case": round(worst, 4)}


def score(setup: Q.Setup, row: dict, rewritten: str) -> dict:
    out = {"kind": row["kind"], "rewrite_changed": rewritten != row["question"]}
    if row["kind"] == "clean" and not row["answerable"]:
        return out
    r = setup.resolved[row["gold_id"]]
    src = setup.by_id[row["gold_id"]]["question"]
    out.update({
        "restored": Q.same_text(rewritten, src) if row["kind"] == "synthetic" else None,
        "off": Q.metrics(Q.search_plain(setup, row["question"]), r),
        "corrector": Q.metrics(Q.ranked(setup, setup.on, row["question"]), r),
        "rewrite": Q.metrics(Q.search_plain(setup, rewritten), r),
    })
    return out


def summarise(rows: dict, seed: int = S.DEFAULT_SEED) -> dict:
    scoring = [i for i, r in rows.items() if r["kind"] in ("synthetic", "misspelled")]
    out: dict = {"scoring_n": len(scoring)}
    if scoring:
        idx = S.resample_matrix(len(scoring), S.DEFAULT_RESAMPLES, seed)
        h = {arm: [rows[i][arm]["hit@5"] for i in scoring] for arm in ("off", "corrector", "rewrite")}
        out["hit@5"] = {arm: int(sum(v)) for arm, v in h.items()}
        out["rewrite_minus_corrector_hit5"] = S.paired_diff_ci(h["rewrite"], h["corrector"], idx)
        out["rewrite_minus_off_hit5"] = S.paired_diff_ci(h["rewrite"], h["off"], idx)
        out["corrector_minus_off_hit5"] = S.paired_diff_ci(h["corrector"], h["off"], idx)
        ci = out["rewrite_minus_corrector_hit5"]
        out["rewrite_beats_corrector_beyond_noise"] = bool(ci["ci_low"] > 0)
        for kind in ("synthetic", "misspelled"):
            ids = [i for i in scoring if rows[i]["kind"] == kind]
            out[kind] = {"n": len(ids), **{f"hit@5_{arm}": int(sum(rows[i][arm]["hit@5"] for i in ids))
                                            for arm in ("off", "corrector", "rewrite")}}
        out["synthetic"]["rewrite_restored"] = sum(1 for i in scoring if rows[i].get("restored"))
        out["rewrite_wins"] = [i for i in scoring
                               if rows[i]["rewrite"]["hit@5"] > rows[i]["corrector"]["hit@5"]]
        out["corrector_wins"] = [i for i in scoring
                                 if rows[i]["corrector"]["hit@5"] > rows[i]["rewrite"]["hit@5"]]
        out["misspelled_ranks"] = {i: {"off": rows[i]["off"]["rank"],
                                       "corrector": rows[i]["corrector"]["rank"],
                                       "rewrite": rows[i]["rewrite"]["rank"]}
                                   for i in scoring if rows[i]["kind"] == "misspelled"}
    clean = [i for i, r in rows.items() if r["kind"] == "clean"]
    answerable = [i for i in clean if "rewrite" in rows[i]]
    out["clean"] = {
        "n": len(clean),
        "rewrite_changed": [i for i in clean if rows[i]["rewrite_changed"]],
        "rewrite_lost_hit5": [i for i in answerable
                              if rows[i]["rewrite"]["hit@5"] < rows[i]["off"]["hit@5"]],
        "rewrite_gained_hit5": [i for i in answerable
                                if rows[i]["rewrite"]["hit@5"] > rows[i]["off"]["hit@5"]],
    }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-usd", type=float, default=0.30, help="cap on new spend in this run")
    parser.add_argument("--max-total-usd", type=float, default=MAX_TOTAL_USD,
                        help="cap on the whole plan's eval spend, counting every cached call")
    parser.add_argument("--estimate-only", action="store_true",
                        help="print the cost estimate and exit (no retrieval, no calls)")
    parser.add_argument("--rpm", type=float, default=10.0, help="requests per minute (throttle)")
    parser.add_argument("--price", action="append", metavar="MODEL=IN,OUT")
    parser.add_argument("--archive", help="local psf/requests tarball at the pinned commit")
    parser.add_argument("--store", help="eval store directory (default: chroma_bench_v3_gen)")
    parser.add_argument("--out", default=RESULTS_PATH)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    from benchmark.v3.generation.run import api_key, parse_prices, write_json

    prices = parse_prices(args.price)
    cache = L.Cache()
    started = time.time()
    setup = Q.load(args.archive, args.store)
    scoring, clean = questions(setup)
    rows_in = scoring + clean
    est = estimate(rows_in, cache, prices)
    spent = cache.total_usd(prices)
    print(f"[rewrite] {est['calls']} questions ({len(scoring)} scoring, {len(clean)} clean); "
          f"{est['new_calls']} new calls, {est['cached_calls']} cached", flush=True)
    print(f"[rewrite] estimated cost: ${est['usd_typical']:.4f} typical, "
          f"${est['usd_worst_case']:.4f} worst case (cap ${args.max_usd:.2f}); "
          f"eval spend so far ${spent:.4f} of the ${args.max_total_usd:.2f} plan cap", flush=True)
    if args.estimate_only:
        return 0
    if est["usd_worst_case"] > args.max_usd:
        print(f"STOPPED: the worst-case estimate is over the ${args.max_usd:.2f} cap; nothing was called.")
        return 2
    key = api_key()
    if est["new_calls"] and not key:
        print("STOPPED: no GOOGLE_API_KEY in .env, and some calls are not cached.")
        return 3

    p_in, p_out = prices[REWRITE_MODEL]
    per_call = (400 * p_in + (EST_OUTPUT_TOKENS + EST_THOUGHT_TOKENS) * p_out) / 1e6
    llm = L.CachedLLM(L.gemini_backend(key) if key else None, cache, max_usd=args.max_usd,
                      rpm=args.rpm, prices=prices, estimate_usd=lambda m: per_call,
                      max_total_usd=args.max_total_usd)
    rows: dict = {}
    try:
        for n, row in enumerate(rows_in, 1):
            reply = llm(REWRITE_MODEL, "rewrite", prompt_for(row["question"]), config=REWRITE_CONFIG)
            rows[row["id"]] = score(setup, row, clean_rewrite(reply.text, row["question"]))
            if n % 25 == 0 or n == len(rows_in):
                print(f"[rewrite] {n}/{len(rows_in)} done", flush=True)
    except L.SpendCapReached as exc:
        print(f"\nSTOPPED: {exc}. Finished calls are cached; rerunning resumes.")
        return 2
    except L.CallFailed as exc:
        print(f"\nSTOPPED: {exc}. Finished calls are cached; rerunning resumes.")
        return 3

    summary = summarise(rows)
    report = {"split": "dev", "model": REWRITE_MODEL, "config": REWRITE_CONFIG,
              "rewrite_prompt_sha256": template_sha(), "store": os.path.basename(setup.chroma_dir),
              "fingerprint": Q.fingerprint(), "estimate": est,
              "thinking_setting_dropped_for": sorted(llm.dropped_thinking),
              "ledger": llm.ledger.summary(), "summary": summary, "per_question": rows,
              "seconds": round(time.time() - started, 1)}
    write_json(args.out, report)
    print_summary(report)
    print(f"\nwritten: {os.path.relpath(args.out, PROJECT_ROOT)}")
    return 0


def print_summary(r: dict) -> None:
    s, led = r["summary"], r["ledger"]
    ci = s["rewrite_minus_corrector_hit5"]
    print(f"\nspend: ${led['new_usd']:.4f} new ({led['new_calls']} new, {led['cached_calls']} cached)"
          + (f"; thinking setting dropped for {r['thinking_setting_dropped_for']}"
             if r["thinking_setting_dropped_for"] else ""))
    print(f"scoring set ({s['scoring_n']}): Hit@5 no correction {s['hit@5']['off']}, "
          f"corrector {s['hit@5']['corrector']}, LLM rewrite {s['hit@5']['rewrite']}")
    for kind in ("synthetic", "misspelled"):
        k = s[kind]
        print(f"  {kind} ({k['n']}): off {k['hit@5_off']}, corrector {k['hit@5_corrector']}, "
              f"rewrite {k['hit@5_rewrite']}")
    print(f"rewrite - corrector Hit@5: {ci['diff']:+.4f} [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]"
          f" -> beats beyond noise: {s['rewrite_beats_corrector_beyond_noise']}")
    print(f"rewrite wins: {s['rewrite_wins']}")
    print(f"corrector wins: {s['corrector_wins']}")
    print(f"real misspelled ranks (off / corrector / rewrite): {s['misspelled_ranks']}")
    c = s["clean"]
    print(f"clean ({c['n']}): rewrite changed {len(c['rewrite_changed'])}; "
          f"lost Hit@5 {c['rewrite_lost_hit5']}; gained {c['rewrite_gained_hit5']}")


if __name__ == "__main__":
    sys.exit(main())
