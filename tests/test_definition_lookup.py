"""Definition lookup (src/definition_lookup.py): off by default, bounded, additive."""

import io

import pytest
from langchain_core.documents import Document

from benchmark.v3 import definition_compare as C
from src import definition_lookup as DL
from src import hybrid_retrieval as H
from src.reranker import RerankFailed


def chunk(text, source="repo/a.py", start=0, page=0):
    return Document(page_content=text,
                    metadata={"source": source, "start_index": start, "page": page})


@pytest.mark.parametrize("text, names", [
    ("def load_all(x):\n    pass", {"load_all"}),
    ("    async def fetch(self):\n", {"fetch"}),
    ("class InvalidJSONError(RequestException):", {"InvalidJSONError"}),
    ("DEFAULT_RETRIES = 0\nNAMES: Final = (1,)", {"DEFAULT_RETRIES", "NAMES"}),
    ("export default function renderPage(a) {", {"renderPage"}),
    ("func (s *Server) Start() error {", {"Start"}),
    ("pub fn parse_line(s: &str) {", {"parse_line"}),
    ("export const maxItems = 3;", {"maxItems"}),
    ("public interface Shape {", {"Shape"}),
])
def test_definition_lines_in_several_languages(text, names):
    assert set(DL.defined_names(text)) == names


def test_uses_are_not_definitions():
    assert DL.defined_names("    x = load_all(1)\nif total == 3:\n    return Shape") == {}


def test_prose_only_follows_identifier_like_words():
    doc = chunk("The session retries when `Retry` is set; see get_adapter and send().",
                source="docs/a.rst")
    assert set(DL.used_names(doc)) == {"get_adapter", "Retry", "send"}


def test_overlapping_chunks_give_one_definition_with_most_of_the_body():
    early = chunk("xxxx\ndef helper():", start=0)
    late = chunk("def helper():\n    return 1", start=5)
    assert DL.DefinitionIndex([early, late]).lookup("helper") == [late]


def test_candidates_skip_known_common_and_present_names():
    top = [chunk("def run():\n    helper()\n    close()\n    run()", start=0)]
    helper = chunk("def helper():\n    pass", source="repo/b.py")
    closes = [chunk("def close():\n    pass", source=f"repo/{i}.py") for i in range(4)]
    index = DL.DefinitionIndex(top + [helper] + closes)
    assert DL.candidates(top, index) == [helper]
    assert DL.candidates(top + [helper], index) == []


def test_select_keeps_the_best_within_the_token_budget():
    docs = [chunk("a" * 400, start=1), chunk("b" * 4000, start=2), chunk("c" * 400, start=3)]
    out = DL.select([(docs[0], 1.0), (docs[1], 3.0), (docs[2], 2.0)], max_tokens=250)
    assert [d.page_content[0] for d in out] == ["c", "a"]
    assert all(d.metadata["retrieval"] == DL.DEFINITION for d in out)
    assert len(DL.select([(chunk("d" * 40, start=i), 1.0) for i in range(9)])) == \
        DL.MAX_DEFINITION_CHUNKS


CHUNKS = [
    chunk("def prepare_body(json):\n    raise InvalidJSONError(json)", "repo/models.py"),
    chunk("class InvalidJSONError(Exception):\n    'A JSON error occurred.'", "repo/errors.py"),
    chunk("the weather in spring is mild", "notes.txt"),
    chunk("nothing to do with it", "other.txt"),
    chunk("a recipe for lemon cake", "cake.txt"),
    chunk("train times from the station", "trains.txt"),
]


class Dense:
    def invoke(self, _query):
        return CHUNKS[:1]


class Rerank:
    def __init__(self, fail_after=None):
        self.calls, self.fail_after = [], fail_after

    def score(self, _query, texts, budget_s=None):
        self.calls.append(len(texts))
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise RerankFailed("timeout")
        return [1.0 / (i + 1) for i in range(len(texts))]


def retriever(mode, reranker=None, log=None):
    return H.HybridRetriever(vector_retriever=Dense(), bm25_index=H.BM25Index(CHUNKS), final_k=1,
                             reranker=reranker or Rerank(), definition_mode=mode,
                             log_stream=log or io.StringIO())


QUESTION = "what JSON error does prepare_body raise"


def test_it_is_off_by_default():
    assert H.DEFINITION_MODE == "off"
    docs = retriever("off").invoke(QUESTION)
    assert [d.page_content for d in docs] == [CHUNKS[0].page_content]


@pytest.mark.parametrize("mode", ["overlap", "rerank"])
def test_definitions_are_added_after_the_unchanged_top_chunks(mode):
    log = io.StringIO()
    docs = retriever(mode, log=log).invoke(QUESTION)
    assert docs[0].page_content == CHUNKS[0].page_content
    assert [d.page_content for d in docs[1:]] == [CHUNKS[1].page_content]
    assert "InvalidJSONError" not in log.getvalue() and "JSON" not in log.getvalue()


def test_running_out_of_rerank_time_keeps_the_word_overlap_order():
    reranker = Rerank(fail_after=1)
    docs = retriever("rerank", reranker).invoke(QUESTION)
    assert len(reranker.calls) == 2 and len(docs) == 2


def test_list_questions_keep_their_own_context():
    r = retriever("overlap")
    assert all(d.metadata.get("retrieval") != DL.DEFINITION
               for d in r.invoke("list all errors prepare_body can raise"))


def test_the_recorded_dev_result_fails_the_bar_so_the_feature_stays_off():
    import json

    with open(C.RESULTS_PATH, encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["scored_split"] == "dev" and report["winner"] is None
    for option in report["options"]:
        assert option["all_parts_in_context"] < C.R1_MIN and not option["eligible"]
        assert option == C.summarise(option["option"], report["per_question"],
                                     report["sandbox_rerank_s_per_pair"])
