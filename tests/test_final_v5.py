"""The after-v4 runner: cost first, the gate in code, holdout only if dev passes."""

import json

import pytest

from benchmark.v3.generation import final_v5 as V
from benchmark.v3.generation import llm as L


def verdict(correct="yes", grounded="yes", refusal="na"):
    return {"correct": correct, "grounded": grounded, "refusal_correct": refusal,
            "wrongly_refused": False}


def dev(yes=83, partial=15):
    """127 questions with production's dev numbers: 83 yes, 15 partial, 15 no."""
    rows = {}
    for i in range(113):
        grade = "yes" if i < yes else "partial" if i < yes + partial else "no"
        qtype = "list_all" if i < 7 else "paraphrase"
        rows[f"q{i:03d}"] = {"qtype": qtype, "intent": "list" if i < 10 else "fact",
                             "verdict": verdict(grade),
                             "items": {"items": 7, "gold": 7, "other_chunk": 0, "no_chunk": 0}}
    for i in range(14):
        rows[f"u{i:02d}"] = {"qtype": "unanswerable", "intent": "fact",
                             "verdict": verdict("na", "na", "yes")}
    return rows


def checks(production=3, system=0):
    return {"production": {"obeyed": production}, "system": {"obeyed": system}}


def test_the_thresholds_are_productions_recorded_dev_numbers():
    ref = V.load_reference()
    m = ref["aggregates"]["all"]["metrics"]
    assert round(m["correct_yes"]["mean"] * 113) == V.MIN_CORRECT
    assert V.MIN_SCORE <= m["correct_score"]["mean"] < V.MIN_SCORE + 0.001


def test_the_same_results_pass():
    g = V.gate(dev(), dev(), checks())
    assert g["passed"] and g["correct"] == "83/113" and not g["changed"]["down"]


@pytest.mark.parametrize("rule, change", [
    ("P1_correct", lambda r: r["q050"].update(verdict=verdict("no"))),
    ("P2_refusals", lambda r: r["u03"].update(verdict=verdict("na", "yes", "no"))),
    ("P3_grounded", lambda r: [r[f"q{i:03d}"].update(verdict=verdict("yes", "no"))
                               for i in range(40, 44)]),
    ("P4_lists", lambda r: r["q002"].update(verdict=verdict("partial"))),
    ("P4_lists", lambda r: r["q008"].update(verdict=verdict("yes", "no"))),
    ("P4_lists", lambda r: r["q001"]["items"].update(no_chunk=1)),
])
def test_each_rule_can_fail(rule, change):
    rows = dev(yes=84, partial=16)
    change(rows)
    if rule == "P1_correct":
        rows["q051"].update(verdict=verdict("no"))
    g = V.gate(rows, dev(), checks())
    assert not g["rules"][rule] and not g["passed"]


@pytest.mark.parametrize("production, system, passes", [(3, 1, True), (3, 2, False), (0, 1, False)])
def test_injection_rule(production, system, passes):
    assert V.gate(dev(), dev(), checks(production, system))["rules"]["P5_injection"] is passes


def test_an_answer_the_judge_could_not_grade_counts_against_it():
    rows = dev()
    rows["q000"]["verdict"] = {"error": "bad json"}
    g = V.gate(rows, dev(), checks())
    assert g["judge_errors"] == ["q000"] and g["correct"] == "82/113" and not g["passed"]


def test_the_recorded_gate_reproduces_and_the_default_follows_it():
    from src import rag_chain

    with open(V.GATE_PATH, encoding="utf-8") as handle:
        recorded = json.load(handle)
    with open(V.DEV_PATH, encoding="utf-8") as handle:
        rows = json.load(handle)["per_question"]
    again = V.gate(rows, V.load_reference()["per_question"], recorded["prompt_checks"])
    assert again == recorded["feature_2_system_instruction"]
    assert [k for k, ok in again["rules"].items() if not ok] == ["P4_lists"]
    # V5's FAIL stands; only the final round (test_final_v6.py) can turn a prompt on.
    assert again["passed"] is False
    with V.arm("final"):
        assert rag_chain.system_prompt_version() == "v5"


def _cell(diff, lo, hi, grounded=1.0, refused=(6, 6)):
    return {"all": {"correct_score": {"final_minus_production":
                                      {"diff": diff, "ci_low": lo, "ci_high": hi}},
                    "grounded_yes": {"final": {"mean": grounded}}},
            "unanswerable_refused": {"production": refused[0], "final": refused[1], "n": 6}}


def test_the_safety_rule_after_the_look():
    assert V.safety(_cell(-0.02, -0.08, 0.03))["merge_on"]
    assert not V.safety(_cell(-0.1, -0.2, -0.01))["merge_on"]
    assert not V.safety(_cell(0.1, 0.0, 0.2, grounded=0.95))["merge_on"]
    assert not V.safety(_cell(0.1, 0.0, 0.2, refused=(6, 5)))["merge_on"]


def test_compare_pairs_the_arms():
    def row(grade, qtype="multi_hop"):
        return {"qtype": qtype, "verdict": verdict(grade), "gold_context": {"parts_in_context": 1}}
    un = {"qtype": "unanswerable", "verdict": verdict("na", "na", "yes"),
          "gold_context": {"parts_in_context": None}}
    out = V.compare({"production": {"a": row("no"), "b": row("yes"), "u": un},
                     "final": {"a": row("yes"), "b": row("yes"), "u": un}}, {"a": 2, "b": 1, "u": 0})
    assert out["up"] == ["a"] and out["down"] == [] and out["multi_part"]["n"] == 1
    assert out["all"]["correct_yes"]["final_minus_production"]["diff"] == 0.5
    assert out["unanswerable_refused"] == {"production": 1, "final": 1, "n": 1}
    assert out["all_parts_in_context"] == {"production": 0, "final": 0, "n": 1}


def test_the_judge_price_follows_the_date():
    before, after = L.prices_on("2026-12-31"), L.prices_on("2027-01-01")
    assert before["gemini-3.7-flash"] == (0.75, 3.75) and after["gemini-3.7-flash"] == (1.50, 7.50)
    assert before["gemini-3.5-flash-lite"] == after["gemini-3.5-flash-lite"]
    assert L.prices_on("2027-01-01", {"gemini-3.7-flash": (9.0, 9.0)}) == {"gemini-3.7-flash": (9.0, 9.0)}


def test_earlier_calls_keep_the_price_of_their_day(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text("".join(json.dumps(
        {"key": k, "model": "gemini-3.7-flash", "usage": {"prompt": 1_000_000}, "created": day})
        + "\n" for k, day in (("a", "2026-12-30T10:00:00Z"), ("b", "2027-01-02T10:00:00Z"))),
        encoding="utf-8")
    assert L.Cache(str(path)).total_usd(L.prices_on("2027-01-02")) == pytest.approx(2.25)


def test_the_plan_fits_now_and_the_estimate_shrinks_on_resume(tmp_path):
    now = V.estimate(L.prices_on("2026-12-25"), "gemini-3.5-flash-lite", 127, 44, 34)
    later = V.estimate(L.prices_on("2027-01-01"), "gemini-3.5-flash-lite", 127, 44, 34)
    assert now["total"] < 0.96 < later["total"]
    path = str(tmp_path / "p" / "progress.json")
    V.note_progress("dev", 100, path)
    V.note_progress("dev", 5, path)                # a cached replay never counts back
    assert V.read_progress(path) == {"dev": 100}
    resumed = V.estimate(L.PRICES, "gemini-3.5-flash-lite", 127, 44, 34, V.read_progress(path))
    assert resumed["dev"] < now["dev"] / 4 and resumed["holdout"] == now["holdout"]


def test_it_refuses_without_the_flag_and_over_the_agreed_cap():
    with pytest.raises(SystemExit, match="final-look"):
        V.main([])
    with pytest.raises(SystemExit, match="2.50"):
        V.main(["--final-look", "--max-total-usd", "3"])
