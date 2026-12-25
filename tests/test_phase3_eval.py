"""
The v4 Phase 3 measurement scripts (benchmark/v3/query_eval.py and
benchmark/v3/generation/rewrite_compare.py), offline: no store, no key.
"""

import json
import os

import pytest

from benchmark.v3 import query_eval as Q
from benchmark.v3.generation import llm as L
from benchmark.v3.generation import rewrite_compare as RC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _m(hit5, rank=None):
    return {"rank": rank, "hit@1": float(rank == 1), "hit@5": float(hit5), "mrr@5": 0.0}


def _typo_row(src, off, on, real=False, edit="swap"):
    return {"source_id": "x", "qtype": "keyword", "edit": edit, "real_word": real,
            "typo_in_corpus": False, "changed": on != off, "fixes": int(on != off),
            "restored": on and not off, "source": _m(src), "off": _m(off), "on": _m(on)}


def test_typo_summary_uses_the_half_recovery_rule_when_loss_is_large():
    rows = {f"t{i}": _typo_row(1, 0, int(i < 3)) for i in range(6)}       # loss 6, recovered 3
    rows["t9"] = _typo_row(1, 1, 1)
    s = Q.summarise_typos(rows)
    assert (s["loss"], s["recovered"], s["pass"]) == (6, 3, True)
    assert s["criterion"] == "recovered >= loss / 2" and s["breakages"] == []
    rows["t8"] = _typo_row(1, 1, 0)                                      # a breakage
    s = Q.summarise_typos(rows)
    assert s["recovered"] == 2 and not s["pass"] and s["breakages"] == ["t8"]


def test_typo_summary_switches_to_no_breakage_when_loss_is_small():
    rows = {"a": _typo_row(1, 0, 0), "b": _typo_row(1, 1, 1), "c": _typo_row(1, 1, 1, real=True)}
    s = Q.summarise_typos(rows)
    assert s["loss"] == 1 and s["pass"] and s["criterion"].startswith("no typo variant")
    assert s["real_word"]["n"] == 1 and s["non_word"]["n"] == 2
    rows["d"] = _typo_row(1, 1, 0)
    assert not Q.summarise_typos(rows)["pass"]


def test_intent_report_counts_per_class_and_lists_confusions(tmp_path):
    labels = tmp_path / "labels.yaml"
    labels.write_text("labeler: claude-ai\nlabels:\n  a: list\n  b: explain\n  c: fact\n")
    qs = [{"id": "a", "question": "List all the steps"},
          {"id": "b", "question": "What is the default timeout?"},
          {"id": "c", "question": "What is the default timeout?"}]
    r = Q.intent_report(qs, str(labels))
    assert r["labeler"] == "claude-ai" and r["correct"] == 2
    assert r["per_class"]["explain"] == {"labelled": 1, "predicted": 0, "correct": 0,
                                         "recall": 0.0, "precision": None}
    assert r["confusions"] == [{"id": "b", "label": "explain", "rule": "fact"}]
    with pytest.raises(SystemExit):
        Q.intent_report(qs[:2], str(labels))


def test_same_text_ignores_case_spacing_and_trailing_punctuation():
    assert Q.same_text("How do I set a timeout?", "how do i  set a timeout")
    assert not Q.same_text("set a timeout", "set a timout")


def test_latency_helper_reports_percentiles():
    class Instant:
        def correct(self, q):
            return q, 0
    r = Q.time_correction(Instant(), ["a", "b", "c", "d"], repeats=5)
    assert r["calls"] == 20 and r["p95_ms"] >= r["p50_ms"] >= 0


# ── rewrite_compare ──────────────────────────────────────────────────────────

def test_clean_rewrite_takes_one_line_and_falls_back_to_the_question():
    assert RC.clean_rewrite('  "set a timeout"\n', "q") == "set a timeout"
    assert RC.clean_rewrite("\n\nfirst\nsecond", "q") == "first"
    assert RC.clean_rewrite("", "orig") == "orig"
    assert RC.clean_rewrite("x" * 501, "orig") == "orig"


def test_the_estimate_counts_only_uncached_calls(tmp_path):
    cache = L.Cache(str(tmp_path / "c.jsonl"))
    rows = [{"question": "set a timout"}, {"question": "digest authentcation"}]
    key = L.cache_key(RC.REWRITE_MODEL, "rewrite", 0, RC.prompt_for("set a timout"),
                      RC.REWRITE_CONFIG)
    cache.put({"key": key, "model": RC.REWRITE_MODEL, "purpose": "rewrite", "sample": 0,
               "text": "set a timeout", "usage": {"prompt": 1, "output": 1, "thoughts": 0},
               "seconds": 0.1})
    est = RC.estimate(rows, cache, L.PRICES)
    assert (est["new_calls"], est["cached_calls"]) == (1, 1)
    assert 0 < est["usd_typical"] < est["usd_worst_case"] < 0.01


def _scored(kind, off, cor, rw, changed=True):
    return {"kind": kind, "rewrite_changed": changed, "restored": None,
            "off": _m(off), "corrector": _m(cor), "rewrite": _m(rw)}


def test_rewrite_summary_applies_the_pre_registered_noise_rule():
    rows = {f"s{i}": _scored("synthetic", 0, 1, 1) for i in range(30)}
    rows["m1"] = _scored("misspelled", 0, 0, 1)
    rows["c1"] = _scored("clean", 1, 1, 0)
    rows["c2"] = {"kind": "clean", "rewrite_changed": False}            # unanswerable
    s = RC.summarise(rows)
    assert s["scoring_n"] == 31 and s["hit@5"] == {"off": 0, "corrector": 30, "rewrite": 31}
    assert s["rewrite_wins"] == ["m1"] and s["corrector_wins"] == []
    assert not s["rewrite_beats_corrector_beyond_noise"]               # one win is noise
    assert s["clean"]["rewrite_lost_hit5"] == ["c1"] and s["clean"]["n"] == 2
    many = {f"s{i}": _scored("synthetic", 0, 0, 1) for i in range(30)}
    assert RC.summarise(many)["rewrite_beats_corrector_beyond_noise"]


def test_a_fake_llm_run_caches_and_scores_without_the_network(tmp_path):
    """The real call path (CachedLLM + rewrite prompt) with a fake backend."""
    calls = []

    def backend(model, prompt, config):
        calls.append(config)
        return "set a timeout", L.Usage(100, 5, 0)

    llm = L.CachedLLM(backend, L.Cache(str(tmp_path / "c.jsonl")), max_usd=0.30, rpm=0)
    for _ in range(2):
        reply = llm(RC.REWRITE_MODEL, "rewrite", RC.prompt_for("set a timout"),
                    config=RC.REWRITE_CONFIG)
    assert reply.cached and len(calls) == 1 and calls[0] == RC.REWRITE_CONFIG
    assert RC.clean_rewrite(reply.text, "set a timout") == "set a timeout"
    assert "{question}" in RC.REWRITE_TEMPLATE and len(RC.template_sha()) == 64


# ── committed results hold no text ───────────────────────────────────────────

@pytest.mark.parametrize("path", [
    os.path.join(ROOT, "benchmark", "v3", "results_phase3.json"),
    os.path.join(ROOT, "benchmark", "v3", "generation", "results", "rewrite_dev.json"),
    os.path.join(ROOT, "benchmark", "v3", "results_phase4_sweep.json"),
    os.path.join(ROOT, "benchmark", "v3", "generation", "results", "dev_phase4.json"),
    os.path.join(ROOT, "benchmark", "v3", "generation", "results", "phase4_report_phase4.json"),
    os.path.join(ROOT, "benchmark", "v3", "generation", "results", "items_phase4_before.json"),
    os.path.join(ROOT, "benchmark", "v3", "generation", "results", "items_phase4_after.json"),
    os.path.join(ROOT, "benchmark", "v3", "generation", "results", "smalldoc_retest_dev.json"),
    os.path.join(ROOT, "benchmark", "v3", "results_phase5b_compare.json"),
    os.path.join(ROOT, "benchmark", "v3", "results_phase5b_compare_laptop.json"),
    os.path.join(ROOT, "benchmark", "v3", "generation", "results", "holdout_phase6.json"),
])
def test_committed_phase3_results_hold_no_question_text(path):
    if not os.path.exists(path):
        pytest.skip(f"{os.path.basename(path)} not written yet")
    from benchmark.v3 import dataset as D
    from benchmark.v3 import typo_variants

    with open(path, encoding="utf-8") as handle:
        blob = handle.read()
    json.loads(blob)
    texts = [q["question"] for q in D.load()["queries"]]
    texts += [t["question"] for t in typo_variants.verify()["items"]]
    leaked = [t for t in texts if len(t) > 12 and t in blob]
    assert not leaked, f"{len(leaked)} question texts found in {os.path.basename(path)}"


# ── v4 Phase 4: the report that applies L3 and S1-S3 ─────────────────────────

def _stats(cached, chain, llm, prompt=1000, out=50):
    return {"cached": cached, "chain_seconds": chain, "llm_seconds": llm,
            "prompt_tokens": prompt, "output_tokens": out, "thought_tokens": 0}


def _v(correct="yes", grounded="yes", refusal_correct="na"):
    return {"correct": correct, "grounded": grounded, "refusal_correct": refusal_correct}


def test_phase4_l3_allows_one_drop_and_no_new_ungrounded_answer():
    from benchmark.v3.generation import phase4_report as P

    base = {"per_question": {q: {"verdict": _v()} for q in ("a", "b", "c")}}
    new = {"per_question": {"a": {"verdict": _v("partial")}, "b": {"verdict": _v()},
                            "c": {"verdict": _v()}}}
    before = {q: {"current": {"items": {"items": 5, "gold": 4, "other_chunk": 1, "no_chunk": 0}}}
              for q in "abc"}
    after = {q: {"current": {"items": {"items": 6, "gold": 5, "other_chunk": 1, "no_chunk": 0}}}
             for q in "abc"}
    r = P.l3(base, new, ["a", "b", "c"], before, after)
    assert r["correct_drops"] == ["a"] and r["pass"] and r["complete"]
    new["per_question"]["b"]["verdict"] = _v("partial")
    assert not P.l3(base, new, ["a", "b", "c"], before, after)["pass"]      # two drops
    new["per_question"]["b"]["verdict"] = _v(grounded="no")
    assert not P.l3(base, new, ["a", "b", "c"], before, after)["pass"]      # newly ungrounded
    worse = {q: {"current": {"items": {"items": 6, "gold": 4, "other_chunk": 0, "no_chunk": 2}}}
             for q in "abc"}
    new["per_question"]["b"]["verdict"] = _v()
    assert not P.l3(base, new, ["a", "b", "c"], before, worse)["pass"]      # more invented items
    assert not P.l3(base, new, ["a", "b", "c"], None, None)["complete"]


def test_phase4_small_document_criteria_and_cached_time():
    from benchmark.v3.generation import phase4_report as P

    ids = [f"q{i}" for i in range(13)]
    base = {"per_question": {i: {"verdict": _v(), "answer_stats": _stats(True, 0.4, 1.0)}
                             for i in ids}}
    rows = {f"{i}@pdf": {"id": i, "answerable": True, "whole_document": True, "verdict": _v(),
                         "answer_stats": _stats(False, 1.2, 1.1, prompt=2500)} for i in ids}
    rows.update({f"u{j}@{d}": {"id": f"u{j}", "answerable": False, "whole_document": True,
                               "verdict": _v("na", "na", "yes"),
                               "answer_stats": _stats(False, 1.0, 1.0)}
                 for j in range(8) for d in ("pdf", "txt")})
    r = P.small_doc(base, {"small_doc": rows}, (0.30, 2.50))
    assert r["s1"]["pass"] and r["s2"]["pass"] and r["whole_document_route"]
    # Cached baseline: 0.4 s chain + 1.0 s recorded model time = 1.4 s; new 1.2 s.
    assert r["s3"]["median_seconds_before"] == 1.4 and r["s3"]["pass"]
    assert r["s3"]["median_prompt_tokens_after"] == 2500
    assert r["s3"]["median_usd_after"] > r["s3"]["median_usd_before"]
    rows["u0@pdf"]["verdict"] = _v("na", "na", "no")
    rows["q0@pdf"]["verdict"] = _v("partial")
    rows["q1@pdf"]["verdict"] = _v("no")
    r = P.small_doc(base, {"small_doc": rows}, (0.30, 2.50))
    assert not r["s2"]["pass"] and r["s2"]["not_refused"] == ["u0@pdf"]
    assert r["s1"]["correct_yes"] == 11 and not r["s1"]["pass"]


def test_the_small_document_arm_needs_a_tagged_dev_run():
    from benchmark.v3.generation import run as R

    with pytest.raises(SystemExit, match="small-doc-arm"):
        R.main(["--small-doc-arm"])


def test_phase4_guard_flags_new_calls_outside_the_changed_contexts():
    from benchmark.v3.generation import phase4_report as P

    sweep = {"l1": {"chosen": "k5+nb"}, "tagged": ["a", "b"],
             "configs": {"k5": {"per_question": {"a": {"chunks": 5}, "b": {"chunks": 5}}},
                         "k5+nb": {"per_question": {"a": {"chunks": 9}, "b": {"chunks": 5}}}}}
    expected = P.expected_changes(sweep)
    assert expected == ["a"]
    run = {"per_question": {"a": {"answer_stats": {"cached": False}},
                            "z": {"answer_stats": {"cached": True}}}}
    assert P.guard(run, expected)["pass"]
    run["per_question"]["z"]["answer_stats"]["cached"] = False
    g = P.guard(run, expected)
    assert not g["pass"] and g["unexpected"] == ["z"]


# ── the small-document re-test (benchmark/v3/generation/smalldoc_latency.py) ──

def _call(row, arm, pipeline, retrieval=0.0, rerank=0.0, pairs=0, warmup=False):
    return {"row": row, "arm": arm, "warmup": warmup, "pipeline_s": pipeline, "llm_s": 0.6,
            "retrieval_s": retrieval, "rerank_s": rerank, "pairs": pairs, "wait_s": 0.0,
            "prompt_tokens": 800 if arm == "on" else 1200, "output_tokens": 30,
            "thought_tokens": 0}


def test_smalldoc_order_alternates_and_the_gate_uses_the_larger_estimate():
    from benchmark.v3.generation import smalldoc_latency as S

    assert [S.order(r) for r in range(3)] == [("on", "off"), ("off", "on"), ("on", "off")]
    calls = [_call("q1", "on", 9.9, warmup=True)]          # warm-up: ignored
    for q in ("q1", "q2", "q3"):
        for _ in range(3):
            calls.append(_call(q, "on", 0.7))
            # off: 0.9 s in all, of which 0.3 s retrieval, 0.1 s rerank of 8 pairs.
            calls.append(_call(q, "off", 0.9, retrieval=0.3, rerank=0.1, pairs=8))
    r = S.summarise(calls, (0.30, 2.50))
    assert r["timed_calls"] == 18 and r["questions"] == 3
    assert r["median_diff_laptop_s"] == -0.2
    # Cloud Run: off = 0.6 s model + 8 x 0.065 s rerank + 0.2 s other x (0.065 / 0.0125).
    assert abs(r["median_diff_cloud_run_s"] - (0.7 - (0.6 + 0.52 + 0.2 * 5.2))) < 1e-3
    assert r["gate_value_s"] == -0.2 and r["pass"] and r["share_on_faster"] == 1.0
    assert r["medians"]["on_prompt_tokens"] == 800 and r["medians"]["off_usd"] > 0


def test_smalldoc_gate_fails_when_the_on_arm_is_slower_by_more_than_half_a_second():
    from benchmark.v3.generation import smalldoc_latency as S

    calls = []
    for q in ("q1", "q2"):
        for _ in range(3):
            calls.append(_call(q, "on", 1.6))
            calls.append(_call(q, "off", 0.9, retrieval=0.3, rerank=0.1, pairs=8))
    r = S.summarise(calls, (0.30, 2.50))
    assert r["median_diff_laptop_s"] == 0.7 and not r["pass"]


# ── v4 Phase 6 (benchmark/v3/generation/phase6.py) ───────────────────────────

def test_phase6_refuses_without_the_final_look_flag():
    from benchmark.v3.generation import phase6 as P

    with pytest.raises(SystemExit, match="final-look"):
        P.main([])


def test_phase6_length_flags_follow_the_phase5_rule():
    from benchmark.v3.generation import phase6 as P

    assert P.length_flag("fact", 121, False) == "too_long"
    assert P.length_flag("fact", 3, False) is None            # a fact may be one word
    assert P.length_flag("explain", 10, False) == "too_short"
    assert P.length_flag("list", 401, False) == "too_long"
    assert P.length_flag("list", 5, True) is None              # refusals are not flagged


def test_phase6_comparison_is_paired_and_lists_flips():
    from benchmark.v3.generation import phase6 as P

    def row(correct, grounded="yes", refused=False):
        return {"verdict": {"correct": correct, "grounded": grounded,
                            "wrongly_refused": refused, "refusal_correct": "na"}}
    rows = {"baseline": {"a": row("no", "na", True), "b": row("yes"), "c": row("partial")},
            "final": {"a": row("yes"), "b": row("yes"), "c": row("partial")}}
    qtypes = {"a": "keyword", "b": "keyword", "c": "paraphrase"}
    c = P.compare(rows, qtypes)
    assert c["flips"]["correct_up"] == ["a"] and c["flips"]["refused_to_answered"] == ["a"]
    assert abs(c["overall"]["correct_score"]["diff"] - 1 / 3) < 1e-9
    assert c["by_qtype"]["keyword"]["correct_yes"] == {"baseline": 1.0, "final": 2.0}


def test_phase6_arm_config_switches_and_restores(monkeypatch):
    from benchmark.v3.generation import phase6 as P
    from src import rag_chain

    monkeypatch.setenv("RAG_SMALL_DOCS", "on")
    current = rag_chain._QA_TEMPLATE
    with P.arm_config("baseline"):
        assert os.environ["RAG_TYPO_CORRECTION"] == "off" and os.environ["RAG_SMALL_DOCS"] == "off"
        assert rag_chain._QA_TEMPLATE != current
    assert rag_chain._QA_TEMPLATE == current and os.environ["RAG_SMALL_DOCS"] == "on"
    with P.arm_config("final"):
        assert "RAG_TYPO_CORRECTION" not in os.environ and "RAG_SMALL_DOCS" not in os.environ
    assert P.verify_prompts()["final"] != P.verify_prompts()["baseline"]


def test_committed_holdout_summary_matches_its_own_verdicts():
    """The published holdout numbers follow from the per-question verdicts."""
    from benchmark.v3 import dataset as D
    from benchmark.v3.generation import phase6 as P

    results = os.path.join(ROOT, "benchmark", "v3", "generation", "results")
    with open(os.path.join(results, "holdout_phase6.json"), encoding="utf-8") as handle:
        report = json.load(handle)
    with open(os.path.join(ROOT, "benchmark", "v3", "split.json"), encoding="utf-8") as handle:
        assignment = json.load(handle)["assignment"]
    rows = report["per_question"]
    holdout = {qid for qid, split in assignment.items() if split == "holdout"}
    assert set(rows["baseline"]) == set(rows["final"]) == holdout
    qtypes = {q["id"]: q["qtype"] for q in D.load()["queries"] if q["id"] in holdout}
    assert json.loads(json.dumps(P.compare(rows, qtypes))) == report["comparison"]
    for arm in P.ARMS:
        graded = [rows[arm][i]["verdict"] for i in holdout if qtypes[i] != "unanswerable"]
        yes = sum(v["correct"] == "yes" for v in graded) / len(graded)
        assert report["headline"]["holdout"][arm]["correct_yes"] == round(yes, 4)
