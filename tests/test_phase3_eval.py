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
