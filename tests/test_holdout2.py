"""The second holdout: frozen, labelled as AI-written, and not a reuse of v3's questions."""

import json
import re
import shutil

import pytest

from benchmark.v3 import dataset as D
from benchmark.v3 import freeze as F
from benchmark.v3 import holdout2 as H


def test_the_frozen_files_still_match_the_manifest():
    manifest = H.verify()
    queries = H.load()
    assert manifest["n_queries"] == len(queries) == 44
    assert manifest["n_multi_part"] == sum(H.n_parts(q) > 1 for q in queries) == 24
    assert manifest["n_answerable"] == len(D.answerable(queries)) == 38


def test_a_changed_question_file_is_refused(tmp_path):
    for rel in H.FROZEN_FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f"{H.PROJECT_ROOT}/{rel}", tmp_path / rel)
    H.verify(root=str(tmp_path))
    with open(tmp_path / H.FROZEN_FILES[0], "a", encoding="utf-8") as handle:
        handle.write("# edited\n")
    with pytest.raises(F.FrozenFileChanged):
        H.verify(root=str(tmp_path))


def test_it_says_that_an_ai_wrote_it():
    with open(H.QUERIES_PATH, encoding="utf-8") as handle:
        text = handle.read()
    assert "NOT HUMAN VALIDATED" in text
    assert "not human validated" in D.load(H.QUERIES_PATH)["labeler"]
    with open(H.MANIFEST_PATH, encoding="utf-8") as handle:
        assert "not human validated" in json.load(handle)["label"]


def test_no_question_or_id_is_reused():
    def norm(text):
        return re.sub(r"\W+", " ", text).strip().casefold()

    old = D.load()["queries"]
    new = H.load()
    assert not {q["id"] for q in old} & {q["id"] for q in new}
    assert not {norm(q["question"]) for q in old} & {norm(q["question"]) for q in new}
    assert len({norm(q["question"]) for q in new}) == len(new)


def test_every_gold_span_has_an_anchor_and_evidence():
    for q in H.load():
        assert bool(q["gold"]) == (q["qtype"] != "unanswerable"), q["id"]
        for entry in q["gold"]:
            assert entry["anchor"].strip() and entry["evidence"].strip(), q["id"]
