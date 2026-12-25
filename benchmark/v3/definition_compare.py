"""
Definition lookup on DEV: does adding the definitions of names used in the top
chunks put every part of a multi-part question in the context?

    python -m benchmark.v3.definition_compare --store chroma_bench_v3_gen [--archive PATH]

Pre-registered in docs/DECISIONS.md ("After v4"): R1 at least 6 of the 15 dev
multi-part questions have every part in the context; R2 no other dev question
loses a gold part; at most 1.0 s added, taking the larger of the measured time
and the Cloud Run estimate (0.065 s per extra rerank pair, other added work
scaled by the per-pair ratio), with the expected rerank under 2.5 s.

All 127 dev questions are retrieved once with the feature off. Each option
then runs on those results, timed on its own, which is what production does
after reranking; the 15 are also run end to end as a check. ``reachable`` is
the ceiling: the parts held by any definition chunk one hop away, before
scoring and the budget.

No model writes text and nothing costs money. The results file holds ids,
counts and timings, no text. Neither holdout is read.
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
from benchmark.v3.multipart_compare import (
    BUDGET_MARGIN_S, CLOUD_RUN_S_PER_PAIR, LATENCY_GATE_S, R1_MIN, RERANK_BUDGET_S, TimedReranker,
)

RESULTS_PATH = os.path.join(V3_DIR, "results_definitions_dev.json")
OPTIONS = {"D1": "overlap", "D2": "rerank"}
REPEATS = 3


def parts_held(ids, resolved) -> set:
    return {p for i in ids for p in resolved.expanded.get(i, ())}


def run(setup: Q.Setup) -> dict:
    from src import definition_lookup as DL
    from src.context_builder import build_context, estimate_tokens
    from src.hybrid_retrieval import LIST_INTENTS, chunk_key
    from src.query_understanding import detect_intent

    timed = TimedReranker(setup.on.reranker)
    base = setup.on.model_copy(update={"definition_mode": "off", "reranker": timed})
    t = time.perf_counter()
    index = DL.DefinitionIndex(base.bm25_index.documents)
    build_s = time.perf_counter() - t
    base._definition_index()

    def ids(docs):
        return [setup.pos[chunk_key(d)] for d in docs]

    base.invoke("warm up")
    rows, pairs, seconds = {}, 0, 0.0
    for q in setup.queries:
        timed.reset()
        docs = base.invoke(q["question"])
        pairs, seconds = pairs + timed.pairs, seconds + timed.seconds
        resolved = setup.resolved.get(q["id"]) if q["qtype"] != "unanswerable" else None
        # List and summary questions keep the v4 Phase 4 context.
        applies = detect_intent(q["question"]) not in LIST_INTENTS
        row = {"applies": applies, "today": {"chunks": len(docs),
                                             "tokens": estimate_tokens(build_context(docs))}}
        if resolved:
            row["n_parts"] = resolved.n_parts
            row["today"]["parts"] = len(parts_held(ids(docs), resolved))
        query = base.correct_query(q["question"])[0]
        found = DL.candidates(docs, index) if applies else []
        row["candidates"] = len(found)
        if resolved:
            row["reachable"] = len(parts_held(ids(docs) + ids(found), resolved))
        for name, mode in OPTIONS.items():
            r = base.model_copy(update={"definition_mode": mode})
            totals, reranks, added = [], [], []
            for _ in range(REPEATS if applies else 0):
                timed.reset()
                t = time.perf_counter()
                added = r._definitions(query, docs, RERANK_BUDGET_S)
                totals.append(time.perf_counter() - t)
                reranks.append(timed.seconds)
            cell = {"added_chunks": len(added), "pairs": timed.pairs if applies else 0,
                    "added_tokens": sum(estimate_tokens(d.page_content) for d in added),
                    "seconds": round(statistics.median(totals), 4) if totals else 0.0,
                    "rerank_seconds": round(statistics.median(reranks), 4) if reranks else 0.0}
            if resolved:
                cell["parts"] = len(parts_held(ids(docs) + ids(added), resolved))
            if (row.get("n_parts") or 0) >= 2:
                cell["end_to_end_same"] = ids(r.invoke(q["question"])) == ids(docs) + ids(added)
            row[name] = cell
        rows[q["id"]] = row
    return {"rows": rows, "index_build_seconds": round(build_s, 4), "index_names": len(index),
            "sandbox_rerank_s_per_pair": round(seconds / pairs, 5) if pairs else 0.0}


def summarise(name: str, rows: dict, per_pair: float) -> dict:
    """One option against R1, R2 and the latency gate."""
    multi = [i for i, r in rows.items() if r.get("n_parts", 0) >= 2]
    others = [i for i, r in rows.items() if "n_parts" in r and i not in multi]
    complete = sorted(i for i in multi if rows[i][name]["parts"] == rows[i]["n_parts"])
    lost = sorted(i for i in others if rows[i][name]["parts"] < rows[i]["today"]["parts"])
    gained = sorted(i for i in multi + others if rows[i][name]["parts"] > rows[i]["today"]["parts"])
    affected = [i for i, r in rows.items() if r[name]["added_chunks"]]
    scale = CLOUD_RUN_S_PER_PAIR / per_pair if per_pair > 0 else 1.0
    ran = [r[name] for r in rows.values() if r["applies"]]
    measured = [c["seconds"] for c in ran]
    cloud = [c["pairs"] * CLOUD_RUN_S_PER_PAIR + max(0.0, c["seconds"] - c["rerank_seconds"]) * scale
             for c in ran]
    med = lambda v: round(statistics.median(v), 3) if v else 0.0
    gate = max(med(measured), med(cloud))
    rerank = (20 + max((c["pairs"] for c in ran), default=0)) * CLOUD_RUN_S_PER_PAIR
    latency_ok = gate <= LATENCY_GATE_S and rerank < RERANK_BUDGET_S - BUDGET_MARGIN_S
    return {
        "option": name, "mode": OPTIONS.get(name, name),
        "all_parts_in_context": len(complete), "of": len(multi), "complete_ids": complete,
        "gained_ids": gained, "r1": len(complete) >= R1_MIN, "r2_lost": lost, "r2": not lost,
        "questions_affected": len(affected),
        "median_added_tokens": med([rows[i][name]["added_tokens"] for i in affected]),
        "added_measured_s": med(measured), "added_cloud_run_s": med(cloud),
        "added_cloud_run_s_max": round(max(cloud, default=0.0), 3),
        "expected_rerank_s_max": round(rerank, 3), "latency_ok": latency_ok,
        "eligible": len(complete) >= R1_MIN and not lost and latency_ok,
    }


def select(summaries: list[dict]) -> str | None:
    ok = [s for s in summaries if s["eligible"]]
    ok.sort(key=lambda s: (-s["all_parts_in_context"], s["added_cloud_run_s"]))
    return ok[0]["option"] if ok else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive")
    parser.add_argument("--store")
    parser.add_argument("--out", default=RESULTS_PATH)
    args = parser.parse_args(argv)
    started = time.time()
    setup = Q.load(args.archive, args.store)
    result = run(setup)
    rows = result.pop("rows")
    multi = [i for i, r in rows.items() if r.get("n_parts", 0) >= 2]
    options = [summarise(n, rows, result["sandbox_rerank_s_per_pair"]) for n in OPTIONS]
    report = {
        "scored_split": "dev", "fingerprint": Q.fingerprint(), **result,
        "cloud_run_s_per_pair": CLOUD_RUN_S_PER_PAIR,
        "today_all_parts": sum(rows[i]["today"]["parts"] == rows[i]["n_parts"] for i in multi),
        "reachable_all_parts": sum(rows[i]["reachable"] == rows[i]["n_parts"] for i in multi),
        "end_to_end_mismatch": sorted(i for i in multi for n in OPTIONS
                                      if not rows[i][n]["end_to_end_same"]),
        "options": options, "winner": select(options), "per_question": rows,
        "seconds": round(time.time() - started, 1),
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
        handle.write("\n")
    print(f"\ntoday {report['today_all_parts']}/{len(multi)} complete; ceiling one hop away "
          f"{report['reachable_all_parts']}/{len(multi)}; index of {report['index_names']} names "
          f"built in {report['index_build_seconds'] * 1000:.0f} ms")
    for s in options:
        print(f"{s['option']} ({s['mode']}): {s['all_parts_in_context']}/{s['of']} complete, "
              f"R2 lost {s['r2_lost'] or 'none'}, {s['questions_affected']} questions affected, "
              f"median +{s['median_added_tokens']:.0f} tokens, added {s['added_measured_s']:.3f} s "
              f"here, {s['added_cloud_run_s']:.3f} s on Cloud Run (max "
              f"{s['added_cloud_run_s_max']:.3f}), {'PASS' if s['eligible'] else 'FAIL'}")
    print(f"winner: {report['winner'] or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
