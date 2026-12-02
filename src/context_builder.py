"""
What the answer prompt sees: neighbour expansion for list and summary
questions, and whole documents for small chats (v4 Phase 4, docs/DECISIONS.md).

Chunks know where they came from: ``source``, ``page`` and ``start_index``
(the character offset of the chunk in its page's text, recorded by the
splitter). Chunks of the same (source, page) sorted by ``start_index`` are the
page in order, overlapping by the splitter's overlap. That is enough to:

* find a chunk's neighbours (the chunk before and after it on the same page);
* merge a run of adjacent chunks into one passage without repeating the
  overlap;
* rebuild every page of a small chat's documents, in order.

Nothing here logs text. Token counts are estimated as characters / 4, the
same rule the roadmap used for the small-document limit.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence

from langchain_core.documents import Document

# A chat at or under this gets whole documents (when the mode is on). Lowered
# from the roadmap's 8,000 to 2,000 tokens: only documents up to 1,716 tokens
# were tested (docs/DECISIONS.md, small-document re-test); larger is untested.
SMALL_DOC_TOKENS = 2000
MAX_CONTEXT_CHUNKS = 12          # list/summary context cap (≈ 3k tokens)
NEIGHBOUR_SEEDS = 3              # neighbours are added around the top 3 chunks
WHOLE_DOCUMENT = "whole_document"
NEIGHBOUR = "neighbour"
_TOUCHING_GAP = 2                # chunks this close (dropped whitespace) are one run

_LIST_LINE = re.compile(r"^\s*(?:[-*•▪◦‣]|\(?\d{1,3}[.)]|\(?[a-zA-Z][.)])\s+\S")


def estimate_tokens(text: str) -> int:
    return len(text) // 4


def page_key(doc: Document) -> tuple:
    """(source, page): the unit inside which chunks are ordered and merged."""
    return (str(doc.metadata.get("source", "")), doc.metadata.get("page"))


def _start(doc: Document) -> int:
    start = doc.metadata.get("start_index")
    return int(start) if start is not None else 0


def list_like(text: str) -> bool:
    """Two or more bulleted or numbered lines: a list runs through this chunk."""
    return sum(1 for line in text.splitlines() if _LIST_LINE.match(line)) >= 2


def merge_run(docs: Sequence[Document]) -> str:
    """
    One passage from chunks of the same page, in order, without repeating the
    overlap: each chunk contributes only what lies past the end of the
    previous one (by ``start_index``). A gap between chunks (whitespace the
    splitter dropped) becomes a newline.
    """
    out: list[str] = []
    end = None
    for d in sorted(docs, key=_start):
        start, text = _start(d), d.page_content
        if end is None:
            out.append(text)
        elif start >= end:
            out.append("\n" + text)
        else:
            out.append(text[end - start:])
        end = max(end or 0, start + len(text))
    return "".join(out)


class NeighbourIndex:
    """Chunks grouped by (source, page), in page order."""

    def __init__(self, chunks: Iterable[Document]):
        pages: dict[tuple, list[Document]] = {}
        for d in chunks:
            pages.setdefault(page_key(d), []).append(d)
        self.pages = {k: sorted(v, key=_start) for k, v in pages.items()}
        self._pos = {(k, _start(d)): i for k, v in self.pages.items() for i, d in enumerate(v)}

    def neighbours(self, doc: Document) -> tuple[list[Document], list[Document]]:
        """(chunks before, chunks after) on the same page, nearest first."""
        key = page_key(doc)
        i = self._pos.get((key, _start(doc)))
        if i is None:
            return [], []
        page = self.pages[key]
        return page[:i][::-1], page[i + 1:]


def expand_with_neighbours(ranked: Sequence[Document], index: NeighbourIndex,
                           seeds: int = NEIGHBOUR_SEEDS,
                           cap: int = MAX_CONTEXT_CHUNKS) -> list[Document]:
    """
    The ranked chunks, then the neighbours of the top ``seeds``: ±1 on the
    same page, and ±2 on a side where the ±1 chunk is list-like (a list
    continues across the boundary). Duplicates are dropped and the total is
    capped at ``cap``; ranked chunks always come first. Added chunks carry
    ``retrieval="neighbour"``.
    """
    seen = {(page_key(d), _start(d)) for d in ranked}
    out = list(ranked[:cap])
    for seed in ranked[:seeds]:
        before, after = index.neighbours(seed)
        for side in (before, after):
            take = side[:1]
            if take and list_like(take[0].page_content):
                take = side[:2]
            for n in take:
                key = (page_key(n), _start(n))
                if key in seen or len(out) >= cap:
                    continue
                seen.add(key)
                out.append(Document(page_content=n.page_content,
                                    metadata={**n.metadata, "retrieval": NEIGHBOUR}))
    return out


def build_context(docs: Sequence[Document]) -> str:
    """
    The prompt's context block. Without neighbour chunks it is exactly what it
    always was (chunks joined by blank lines), so unchanged questions send an
    unchanged prompt. With neighbours, chunks of the same page are merged into
    passages (in the order their best-ranked chunk appeared), so overlaps and
    adjacent chunks are not repeated.
    """
    if not any(d.metadata.get("retrieval") == NEIGHBOUR for d in docs):
        return "\n\n".join(d.page_content for d in docs)
    groups: dict[tuple, list[Document]] = {}
    for d in docs:
        groups.setdefault(page_key(d), []).append(d)
    passages = []
    for members in groups.values():
        # Split a page's chunks into runs of touching chunks; merge each run.
        run: list[Document] = []
        end = 0
        for d in sorted(members, key=_start):
            start = _start(d)
            if run and start > end + _TOUCHING_GAP:
                passages.append(merge_run(run))
                run = []
            end = start + len(d.page_content) if not run else max(end, start + len(d.page_content))
            run.append(d)
        if run:
            passages.append(merge_run(run))
    return "\n\n".join(passages)


# ── small-document mode ──────────────────────────────────────────────────────

def _label(doc: Document) -> str:
    from src.citations import citation_display_name, format_location

    name = citation_display_name(doc)
    ext = os.path.splitext(str(doc.metadata.get("source", "")))[1].lower()
    if ext in {".pdf", ".pptx"} and doc.metadata.get("page") is not None:
        return f"{name}, {format_location(doc, 1).lower()}"
    return name


def whole_documents(chunks: Sequence[Document]) -> list[Document]:
    """
    Every page of the chat's documents, rebuilt from its chunks with the
    overlaps removed, in file then page order. Each is a Document marked
    ``retrieval="whole_document"`` with its file's metadata, so citations
    and sources work as for chunks.
    """
    pages: dict[tuple, list[Document]] = {}
    for d in chunks:
        pages.setdefault(page_key(d), []).append(d)

    def order(key):
        source, page = key
        return (source, -1 if page is None else int(page))

    out = []
    for key in sorted(pages, key=order):
        members = pages[key]
        meta = {k: v for k, v in members[0].metadata.items()
                if k not in ("start_index", "rerank_score", "retrieval")}
        meta.update(start_index=0, retrieval=WHOLE_DOCUMENT)
        out.append(Document(page_content=merge_run(members), metadata=meta))
    return out


def small_document_pages(chunks: Sequence[Document],
                         limit: int = SMALL_DOC_TOKENS) -> list[Document] | None:
    """The whole documents if they total ``limit`` tokens or less, else None."""
    if not chunks:
        return None
    pages = whole_documents(chunks)
    if sum(estimate_tokens(p.page_content) for p in pages) > limit:
        return None
    return pages


def whole_document_context(pages: Sequence[Document]) -> str:
    """The prompt's context block in small-document mode: each page labelled."""
    return "\n\n".join(f"[{_label(p)}]\n{p.page_content}" for p in pages)
