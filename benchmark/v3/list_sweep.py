"""
v4 Phase 4: the list-context sweep on DEV (criteria L1 and L2 in docs/DECISIONS.md).

    python -m benchmark.v3.list_sweep --store chroma_bench_v3_gen [--archive PATH]

Writes benchmark/v3/results_phase4_sweep.json (ids, counts, coverage, token
estimates; no text).

* Configurations: k in {5, 8, 10, 12} x neighbours off/on (capped at
  src/context_builder.MAX_CONTEXT_CHUNKS), applied to the questions the
  intent rules tag list or summary, exactly as production would.
* L1: list_all chunk coverage of the context (share of the chunks overlapping
  a gold span that are in what the model gets) against context tokens
  (characters / 4 of the context block the chain would build). Among the
  configurations gaining >= 10 points over k = 5, the best gain per extra
  token is chosen; if none gains 10 points, nothing ships.
* L2: every untagged question keeps exactly its committed top 5
  (results_dev.json), run with the largest configuration; the tagged
  questions that are not list_all lose no gold part from their context.
* For information only (cannot ship in Phase 4): the ungated variant, k = 10
  for every question, on the multi-part questions.

Holdout is never read.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

V3_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(V3_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.v3 import gold as G
from benchmark.v3 import query_eval as Q

RESULTS_PATH = os.path.join(V3_DIR, "results_phase4_sweep.json")
DEV_RESULTS_PATH = os.path.join(V3_DIR, "results_dev.json")
CONFIGS = [(5, False), (8, False), (10, False), (12, False),
           (5, True), (8, True), (10, True)]
MIN_GAIN = 0.10
UNGATED_K = 10


def context_of(setup: Q.Setup, docs: list) -> tuple[list[int], int]:
    from src.context_builder import build_context, estimate_tokens
    from src.hybrid_retrieval import chunk_key

    return [setup.pos[chunk_key(d)] for d in docs], estimate_tokens(build_context(docs))


def parts_in(context: list[int], resolved) -> int:
    return len({p for i in context for p in resolved.expanded.get(i, ())})


def coverage(context: list[int], resolved) -> float:
    direct = resolved.direct
    return len(set(context) & set(direct)) / len(direct)


def choose(configs: dict, baseline: str = "k5") -> dict:
    """L1: best coverage gain per extra token among those gaining >= MIN_GAIN."""
    base = configs[baseline]
    eligible = []
    for name, c in configs.items():
        gain = c["list_all_coverage"] - base["list_all_coverage"]
        extra = c["list_all_tokens"] - base["list_all_tokens"]
        c["gain"] = round(gain, 4)
        c["extra_tokens"] = round(extra, 1)
        c["gain_per_1k_tokens"] = round(1000 * gain / extra, 4) if extra > 0 else None
        if gain >= MIN_GAIN - 1e-9 and extra > 0:
            eligible.append((gain / extra, -extra, name))
    if not eligible:
        return {"chosen": None, "reason": f"no configuration gains {MIN_GAIN:.0%} or more"}
    eligible.sort(reverse=True)
    return {"chosen": eligible[0][2], "eligible": [e[2] for e in eligible]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive")
    parser.add_argument("--store")
    parser.add_argument("--out", default=RESULTS_PATH)
    args = parser.parse_args(argv)

    from src.query_understanding import detect_intent

    started = time.time()
    setup = Q.load(args.archive, args.store)
    intents = {q["id"]: detect_intent(q["question"]) for q in setup.queries}
    tagged = [q for q in setup.queries if intents[q["id"]] in ("list", "summary")]
    # All 7 list_all questions, as pre-registered (69.0% at k = 5): one the
    # rules miss (lst-03) keeps 5 chunks in every configuration.
    list_all = [q for q in setup.queries if q["qtype"] == "list_all"]
    scored = tagged + [q for q in list_all if q not in tagged]
    other_tagged = [q for q in tagged if q["qtype"] not in ("list_all", "unanswerable")]
    print(f"[phase4] tagged list/summary: {[q['id'] for q in tagged]}", flush=True)

    configs: dict = {}
    for k, nb in CONFIGS:
        name = f"k{k}" + ("+nb" if nb else "")
        r = setup.on.model_copy(update={"list_k": k, "list_neighbours": nb})
        rows = {}
        for q in scored:
            ctx, tokens = context_of(setup, r.invoke(q["question"]))
            row = {"chunks": len(ctx), "tokens": tokens}
            if q["qtype"] != "unanswerable":
                res = setup.resolved[q["id"]]
                row["parts"] = parts_in(ctx, res)
                row["n_parts"] = res.n_parts
                if q["qtype"] == "list_all":
                    row["coverage"] = round(coverage(ctx, res), 4)
            rows[q["id"]] = row
        la = [rows[q["id"]] for q in list_all]
        configs[name] = {
            "k": k, "neighbours": nb, "per_question": rows,
            "list_all_coverage": round(sum(x["coverage"] for x in la) / len(la), 4),
            "list_all_tokens": round(sum(x["tokens"] for x in la) / len(la), 1),
            "tagged_tokens": round(sum(rows[q["id"]]["tokens"] for q in tagged) / len(tagged), 1),
            "tagged_chunks": round(sum(rows[q["id"]]["chunks"] for q in tagged) / len(tagged), 2),
        }
        print(f"[phase4] {name}: list_all coverage {configs[name]['list_all_coverage']:.3f}, "
              f"tokens {configs[name]['list_all_tokens']:.0f}", flush=True)
    decision = choose(configs)

    # L2 (a): untagged questions keep their committed top 5, with the largest config.
    with open(DEV_RESULTS_PATH, encoding="utf-8") as handle:
        committed = json.load(handle)["per_query"]
    widest = setup.on.model_copy(update={"list_k": 12, "list_neighbours": True})
    moved = []
    for q in setup.queries:
        if q in tagged:
            continue
        top = [f"{G.chunk_file(setup.chunks[i])}@{setup.chunks[i].metadata.get('start_index')}"
               for i in context_of(setup, widest.invoke(q["question"]))[0][:5]]
        if top != committed[q["id"]]["top5"]["production"]:
            moved.append(q["id"])
    # L2 (b): tagged non-list_all questions lose no gold part (vs k = 5).
    lost = {}
    if decision["chosen"]:
        chosen = configs[decision["chosen"]]["per_question"]
        base = configs["k5"]["per_question"]
        lost = {q["id"]: [base[q["id"]]["parts"], chosen[q["id"]]["parts"]]
                for q in other_tagged if chosen[q["id"]]["parts"] < base[q["id"]]["parts"]}

    # Information only: ungated k = 10 on the multi-part questions.
    ungated = setup.on.model_copy(update={"final_k": UNGATED_K})
    multi = [q for q in setup.queries if q["qtype"] != "unanswerable"
             and setup.resolved[q["id"]].n_parts >= 2]
    mp = {}
    for q in multi:
        res = setup.resolved[q["id"]]
        ctx10, tok10 = context_of(setup, ungated.invoke(q["question"]))
        mp[q["id"]] = {"n_parts": res.n_parts, "parts@5": parts_in(ctx10[:5], res),
                       "parts@10": parts_in(ctx10, res), "tokens@10": tok10}
    all5 = sum(r["parts@5"] == r["n_parts"] for r in mp.values())
    all10 = sum(r["parts@10"] == r["n_parts"] for r in mp.values())

    report = {
        "scored_split": "dev", "store": os.path.basename(setup.chroma_dir),
        "fingerprint": Q.fingerprint(),
        "tagged": [q["id"] for q in tagged], "list_all": [q["id"] for q in list_all],
        "list_all_untagged": [q["id"] for q in list_all if q not in tagged],
        "configs": configs, "l1": decision,
        "l2": {"untagged_checked": len(setup.queries) - len(tagged),
               "untagged_top5_moved": moved, "tagged_parts_lost": lost,
               "pass": not moved and not lost},
        "ungated_k10_multi_part": {"n": len(mp), "all_parts@5": all5, "all_parts@10": all10,
                                   "per_question": mp, "note": "information only"},
        "seconds": round(time.time() - started, 1),
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
        handle.write("\n")
    print_summary(report)
    print(f"written: {os.path.relpath(args.out, PROJECT_ROOT)}")
    return 0


def print_summary(r: dict) -> None:
    print("\nconfig      coverage  gain   tokens  extra  gain/1k tok")
    for name, c in r["configs"].items():
        g = c.get("gain_per_1k_tokens")
        print(f"{name:10s}  {c['list_all_coverage']:.3f}  {c.get('gain', 0):+.3f}  "
              f"{c['list_all_tokens']:6.0f}  {c.get('extra_tokens', 0):+6.0f}  "
              f"{'-' if g is None else f'{g:.3f}'}")
    print(f"L1: {r['l1']}")
    print(f"L2: untagged moved {r['l2']['untagged_top5_moved']}, tagged parts lost "
          f"{r['l2']['tagged_parts_lost']} -> {'PASS' if r['l2']['pass'] else 'FAIL'}")
    u = r["ungated_k10_multi_part"]
    print(f"info: ungated k=10, multi-part all-parts {u['all_parts@5']}/{u['n']} @5 -> "
          f"{u['all_parts@10']}/{u['n']} @10")


if __name__ == "__main__":
    sys.exit(main())
