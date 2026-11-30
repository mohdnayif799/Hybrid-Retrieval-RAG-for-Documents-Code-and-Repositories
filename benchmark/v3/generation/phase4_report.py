"""
v4 Phase 4: apply the pre-registered criteria L3 and S1-S3 (docs/DECISIONS.md).

    python -m benchmark.v3.generation.phase4_report --tag phase4

Reads results/dev_<tag>.json (the tagged laptop run, with its small_doc
arm), results/dev_typo.json (current production before Phase 4) and, when
present, the list-item counts written by answer_features --items before and
after the change (results/items_phase4_before.json, items_phase4_after.json).
Reads files only: no model call, no retrieval, no text. Prints each
criterion and writes results/phase4_report_dev.json.

* Guard: which questions made new answer calls in the tagged run (only
  questions whose context changed should).
* L3, on the questions the intent rules tag list or summary: correct drops
  for at most 1 question; no answer goes from grounded to ungrounded; the
  list-item check is not worse in total (gold-supported items not fewer,
  unsupported items not more).
* S1: at least 12 of the 13 answerable small-document questions correct
  ("yes"), grounded at least 97% of the graded ones.
* S2: all 16 unanswerable checks refused.
* S3: median answer time on the 13 no more than 0.5 s slower than today on
  the laptop's clock, with prompt tokens and answer cost per question beside
  it. Time is the chain's own time plus, for an answer served from the
  cache, the model time recorded when it was first made.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

GENERATION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(GENERATION_DIR)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

RESULTS_DIR = os.path.join(GENERATION_DIR, "results")
SWEEP_PATH = os.path.join(PROJECT_ROOT, "benchmark", "v3", "results_phase4_sweep.json")
SCORE = {"yes": 1.0, "partial": 0.5, "no": 0.0}
MAX_CORRECT_DROPS = 1
S1_MIN_CORRECT = 12
S1_MIN_GROUNDED = 0.97
S2_CHECKS = 16
S3_MAX_SLOWER_S = 0.5


def _ok(v: dict | None) -> bool:
    return bool(v) and "error" not in v


def end_to_end_s(stats: dict) -> float:
    """
    Chain time without the harness's own waiting, plus the recorded model
    time when the answer came from the cache. Results written before the
    wait was recorded (Phase 4's own run) have no ``wait_seconds``, so their
    numbers are unchanged; DECISIONS explains why S3 failed on them.
    """
    chain = stats["chain_seconds"] - stats.get("wait_seconds", 0.0)
    return chain + (stats["llm_seconds"] if stats.get("cached") else 0.0)


def answer_usd(stats: dict, price: tuple[float, float]) -> float:
    p_in, p_out = price
    return (stats["prompt_tokens"] * p_in
            + (stats["output_tokens"] + stats["thought_tokens"]) * p_out) / 1e6


def expected_changes(sweep: dict) -> list[str]:
    """Tagged questions whose context the chosen configuration changes."""
    chosen = sweep["l1"].get("chosen")
    if not chosen:
        return []
    base, new = sweep["configs"]["k5"]["per_question"], sweep["configs"][chosen]["per_question"]
    return sorted(q for q in sweep["tagged"] if new[q]["chunks"] != base[q]["chunks"])


def guard(new: dict, expected: list[str]) -> dict:
    fresh = sorted(i for i, r in new["per_question"].items()
                   if not r["answer_stats"].get("cached", True))
    return {"new_answer_calls": fresh, "n": len(fresh), "expected": expected,
            "unexpected": sorted(set(fresh) - set(expected)),
            "pass": set(fresh) <= set(expected)}


def l3(base: dict, new: dict, tagged: list, items_before: dict | None,
       items_after: dict | None) -> dict:
    a, b = base["per_question"], new["per_question"]
    drops, ungrounded, flips = [], [], {}
    for i in tagged:
        va, vb = a[i]["verdict"], b[i]["verdict"]
        if not (_ok(va) and _ok(vb)):
            continue
        sa, sb = SCORE.get(va.get("correct"), 0.0), SCORE.get(vb.get("correct"), 0.0)
        if sb < sa:
            drops.append(i)
        if va.get("grounded") == "yes" and vb.get("grounded") == "no":
            ungrounded.append(i)
        if va.get("correct") != vb.get("correct"):
            flips[i] = [va.get("correct"), vb.get("correct")]
    out = {"questions": tagged, "correct_drops": drops, "grounded_yes_to_no": ungrounded,
           "correct_changes": flips}
    items_ok = None
    if items_before is not None and items_after is not None:
        def total(items, key):
            return sum(((items.get(i) or {}).get("current") or {}).get("items", {}).get(key, 0)
                       for i in tagged)
        before = {k: total(items_before, k) for k in ("items", "gold", "other_chunk", "no_chunk")}
        after = {k: total(items_after, k) for k in ("items", "gold", "other_chunk", "no_chunk")}
        items_ok = after["gold"] >= before["gold"] and after["no_chunk"] <= before["no_chunk"]
        out["items_before"], out["items_after"] = before, after
    out["items_ok"] = items_ok
    out["pass"] = (len(drops) <= MAX_CORRECT_DROPS and not ungrounded and items_ok is not False)
    out["complete"] = items_ok is not None
    return out


def small_doc(base: dict, new: dict, price: tuple[float, float]) -> dict:
    rows = new.get("small_doc") or {}
    answerable = {k: r for k, r in rows.items() if r["answerable"]}
    unanswerable = {k: r for k, r in rows.items() if not r["answerable"]}
    graded = [r["verdict"] for r in answerable.values()
              if _ok(r["verdict"]) and r["verdict"].get("grounded") != "na"]
    correct = sum(_ok(r["verdict"]) and r["verdict"].get("correct") == "yes"
                  for r in answerable.values())
    grounded = (sum(v["grounded"] == "yes" for v in graded) / len(graded)) if graded else None
    refused = sum(_ok(r["verdict"]) and r["verdict"].get("refusal_correct") == "yes"
                  for r in unanswerable.values())

    per, slower = {}, []
    for key, r in sorted(answerable.items()):
        before = base["per_question"][r["id"]]
        sa, sb = before["answer_stats"], r["answer_stats"]
        per[key] = {
            "correct_before": before["verdict"].get("correct"),
            "correct_after": r["verdict"].get("correct"),
            "seconds_before": round(end_to_end_s(sa), 3), "seconds_after": round(end_to_end_s(sb), 3),
            "prompt_tokens_before": sa["prompt_tokens"], "prompt_tokens_after": sb["prompt_tokens"],
            "usd_before": round(answer_usd(sa, price), 6), "usd_after": round(answer_usd(sb, price), 6),
        }
        slower.append(end_to_end_s(sb) - end_to_end_s(sa))

    def med(key):
        values = [v[key] for v in per.values()]
        return round(statistics.median(values), 6) if values else None

    s3_delta = round(statistics.median(slower), 3) if slower else None
    return {
        "s1": {"answerable": len(answerable), "correct_yes": correct,
               "correct_before": sum(base["per_question"][r["id"]]["verdict"].get("correct") == "yes"
                                     for r in answerable.values()),
               "grounded": None if grounded is None else round(grounded, 4),
               "pass": len(answerable) == 13 and correct >= S1_MIN_CORRECT
               and grounded is not None and grounded >= S1_MIN_GROUNDED},
        "s2": {"checks": len(unanswerable), "refused": refused,
               "not_refused": sorted(k for k, r in unanswerable.items()
                                     if not (_ok(r["verdict"])
                                             and r["verdict"].get("refusal_correct") == "yes")),
               "pass": len(unanswerable) == S2_CHECKS and refused == S2_CHECKS},
        "s3": {"median_slower_s": s3_delta,
               "median_seconds_before": med("seconds_before"),
               "median_seconds_after": med("seconds_after"),
               "median_prompt_tokens_before": med("prompt_tokens_before"),
               "median_prompt_tokens_after": med("prompt_tokens_after"),
               "median_usd_before": med("usd_before"), "median_usd_after": med("usd_after"),
               "pass": s3_delta is not None and s3_delta <= S3_MAX_SLOWER_S},
        "per_question": per,
        "whole_document_route": all(r.get("whole_document") for r in rows.values()),
    }


def _load(name: str) -> dict | None:
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def report(tag: str, base_name: str = "dev_typo") -> dict:
    from benchmark.v3.generation import llm as L

    new, base = _load(f"dev_{tag}.json"), _load(f"{base_name}.json")
    if new is None or base is None:
        raise SystemExit(f"need results/dev_{tag}.json and results/{base_name}.json")
    for key in ("judge_model", "judge_prompt_sha256", "answer_prompt_sha256", "manifest_sha256"):
        if base.get(key) != new.get(key):
            raise SystemExit(f"not comparable: {key} differs")
    with open(SWEEP_PATH, encoding="utf-8") as handle:
        sweep = json.load(handle)
    tagged = sweep["tagged"]
    price = tuple(new.get("prices_usd_per_1m", {}).get(new["answer_model"])
                  or L.PRICES[new["answer_model"]])
    out = {"tag": tag, "base": base_name, "guard": guard(new, expected_changes(sweep)),
           "l3": l3(base, new, tagged, _load("items_phase4_before.json"),
                    _load("items_phase4_after.json")),
           "small_doc": small_doc(base, new, price)}
    sd = out["small_doc"]
    out["pass"] = {"list_change": out["l3"]["pass"] and out["l3"]["complete"]
                   and out["guard"]["pass"],
                   "small_document_mode": sd["s1"]["pass"] and sd["s2"]["pass"] and sd["s3"]["pass"]
                   and sd["whole_document_route"]}
    return out


def print_report(r: dict) -> None:
    g, l3r, sd = r["guard"], r["l3"], r["small_doc"]
    print(f"GUARD: new answer calls in the tagged run: {g['n']} {g['new_answer_calls']}; "
          f"expected only {g['expected']}; unexpected {g['unexpected']} -> "
          f"{'PASS' if g['pass'] else 'FAIL'}")
    print(f"L3 ({len(l3r['questions'])} list/summary questions): correct drops "
          f"{l3r['correct_drops']} (max {MAX_CORRECT_DROPS}); grounded yes->no "
          f"{l3r['grounded_yes_to_no']}; changes {l3r['correct_changes']}")
    if l3r["complete"]:
        print(f"   list items before {l3r['items_before']} -> after {l3r['items_after']}")
    else:
        print("   list items: not measured (run answer_features --items, before and after)")
    print(f"   -> {'PASS' if l3r['pass'] and l3r['complete'] else 'FAIL or incomplete'}")
    s1, s2, s3 = sd["s1"], sd["s2"], sd["s3"]
    print(f"S1: correct {s1['correct_yes']}/{s1['answerable']} (before {s1['correct_before']}), "
          f"grounded {s1['grounded']} -> {'PASS' if s1['pass'] else 'FAIL'}")
    print(f"S2: refused {s2['refused']}/{s2['checks']} {s2['not_refused'] or ''} -> "
          f"{'PASS' if s2['pass'] else 'FAIL'}")
    print(f"S3: median {s3['median_seconds_before']} s -> {s3['median_seconds_after']} s "
          f"(slower by {s3['median_slower_s']} s; max {S3_MAX_SLOWER_S}) -> "
          f"{'PASS' if s3['pass'] else 'FAIL'}")
    print(f"    prompt tokens {s3['median_prompt_tokens_before']} -> "
          f"{s3['median_prompt_tokens_after']}; answer cost ${s3['median_usd_before']} -> "
          f"${s3['median_usd_after']} per question (medians)")
    print(f"whole-document route on every small-doc check: {sd['whole_document_route']}")
    print(f"DECISION: list change {'ships' if r['pass']['list_change'] else 'does not ship'}; "
          f"small-document mode {'ships' if r['pass']['small_document_mode'] else 'does not ship'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--base", default="dev_typo")
    args = parser.parse_args(argv)
    r = report(args.tag, args.base)
    print_report(r)
    path = os.path.join(RESULTS_DIR, f"phase4_report_{args.tag}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(r, handle, indent=1)
        handle.write("\n")
    print(f"\nwritten: {os.path.relpath(path, PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
