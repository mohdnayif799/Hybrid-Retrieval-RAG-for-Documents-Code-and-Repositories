"""
Definition lookup: a second hop from the retrieved code to the code it uses
(docs/DECISIONS.md, "After v4: definition lookup").

A question such as "what does X raise, and which class is that?" needs two
chunks: the code that uses a name and the code that defines it. Retrieval
often finds only the first. This module takes the identifiers used in the top
chunks, finds the chunks of the same chat that define them, and picks the best
few within a fixed token budget. There is no model call that writes text.

* ``DefinitionIndex`` maps a name to the chunks that define it. It is built
  once per chat from the chunks already in memory, by line patterns, so it
  needs no parser and works on a chunk that starts in the middle of a file.
* ``candidates`` lists the definition chunks reachable from the top chunks.
* ``select`` keeps the best-scored ones that fit the budget.

Nothing here logs text.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence

from langchain_core.documents import Document

from src.code_languages import EXTENSION_LANGUAGE
from src.context_builder import estimate_tokens, page_key

DEFINITION = "definition"        # metadata["retrieval"] of an added chunk
MAX_DEFINITION_TOKENS = 1000
MAX_DEFINITION_CHUNKS = 4
MAX_SCORED = 12                  # chunks the cross-encoder may score
MAX_DEFINING_CHUNKS = 3          # a name defined in more places is too common to follow

_PROSE_EXTENSIONS = frozenset({".md", ".rst", ".html"})
_CODE_EXTENSIONS = frozenset(EXTENSION_LANGUAGE) - _PROSE_EXTENSIONS

_NAME = r"([A-Za-z_$][\w$]*)"
_MODIFIERS = (r"(?:(?:export|default|public|private|protected|internal|static|final|abstract|"
              r"async|override|virtual|sealed|open|data|pub(?:\([^)]*\))?|unsafe|inline)\s+)*")
_DEFINITION_LINES = tuple(re.compile(p, re.MULTILINE) for p in (
    # def f / class C / function f / func (r *T) f / fn f / struct S / interface I ...
    rf"^[ \t]*{_MODIFIERS}(?:def|class|function\*?|func(?:[ \t]*\([^)\n]*\))?|fn|fun|struct|"
    rf"interface|enum|trait|protocol|module|object|type)[ \t]+{_NAME}",
    # const NAME = / let NAME = / var NAME = / val NAME =
    rf"^[ \t]*{_MODIFIERS}(?:const|let|var|val)[ \t]+{_NAME}[^=\n]*=(?!=)",
    # NAME = value / NAME: Type = value, at the start of a line (module constants)
    rf"^{_NAME}[ \t]*(?::[^=\n]+)?=(?!=)",
))
_WORD = re.compile(r"[A-Za-z_$][\w$]*")
_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_CALL = re.compile(rf"{_NAME}\(")


def is_code(doc: Document) -> bool:
    ext = os.path.splitext(str(doc.metadata.get("source", "")))[1].lower()
    return ext in _CODE_EXTENSIONS


def _looks_like_identifier(word: str) -> bool:
    return "_" in word.strip("_") or bool(re.search(r"[a-z0-9][A-Z]", word))


def defined_names(text: str) -> dict[str, int]:
    """name -> offset of its first definition line in this text."""
    found: dict[str, int] = {}
    for pattern in _DEFINITION_LINES:
        for match in pattern.finditer(text):
            name, at = match.group(1), match.start(1)
            if len(name) >= 3 and at < found.get(name, len(text) + 1):
                found[name] = at
    return found


def used_names(doc: Document) -> list[str]:
    """
    Identifiers a chunk mentions, in order. Every word counts in code. In
    prose only words that look like identifiers, sit in backticks or are
    written as a call count, so ordinary words are not followed.
    """
    text = doc.page_content
    if is_code(doc):
        words = _WORD.findall(text)
    else:
        words = [w for w in _WORD.findall(text) if _looks_like_identifier(w)]
        words += [w for span in _CODE_SPAN.findall(text) for w in _WORD.findall(span)]
        words += _CALL.findall(text)
    return list(dict.fromkeys(w for w in words if len(w) >= 3))


def _key(doc: Document) -> tuple:
    return page_key(doc), doc.metadata.get("start_index"), doc.page_content


class DefinitionIndex:
    """name -> chunks that define it, for one chat."""

    def __init__(self, chunks: Iterable[Document]):
        found: dict[str, dict[tuple, tuple[int, int, Document]]] = {}
        for order, doc in enumerate(chunks):
            if not is_code(doc):
                continue
            start = doc.metadata.get("start_index") or 0
            for name, offset in defined_names(doc.page_content).items():
                # Overlapping chunks can both hold one definition line. Keep
                # the chunk where it comes first: it shows most of the body.
                place = (page_key(doc), start + offset)
                kept = found.setdefault(name, {}).get(place)
                if kept is None or offset < kept[0]:
                    found[name][place] = (offset, order, doc)
        self._by_name = {name: [doc for _, _, doc in sorted(v.values(), key=lambda t: t[1])]
                         for name, v in found.items()}

    def __len__(self) -> int:
        return len(self._by_name)

    def lookup(self, name: str) -> list[Document]:
        return self._by_name.get(name, [])


def candidates(top: Sequence[Document], index: DefinitionIndex,
               max_defining: int = MAX_DEFINING_CHUNKS) -> list[Document]:
    """
    Chunks that define an identifier used in ``top``, without those already in
    ``top``, in the order the identifiers appear. A name defined in the top
    chunks is not looked up again, and neither is a name with many
    definitions (``get``, ``close``): there is no telling which one is meant.
    """
    have = {_key(d) for d in top}
    known = {name for d in top if is_code(d) for name in defined_names(d.page_content)}
    out: dict[tuple, Document] = {}
    for doc in top:
        for name in used_names(doc):
            if name in known:
                continue
            places = index.lookup(name)
            if not places or len(places) > max_defining:
                continue
            for d in places:
                if _key(d) not in have:
                    out.setdefault(_key(d), d)
    return list(out.values())


def select(scored: Sequence[tuple[Document, float]], max_tokens: int = MAX_DEFINITION_TOKENS,
           max_chunks: int = MAX_DEFINITION_CHUNKS) -> list[Document]:
    """The best-scored chunks that fit the budget, best first, marked as added."""
    out: list[Document] = []
    left = max_tokens
    for doc, _score in sorted(scored, key=lambda pair: -pair[1]):
        cost = estimate_tokens(doc.page_content)
        if len(out) >= max_chunks:
            break
        if cost > left:
            continue
        left -= cost
        out.append(Document(page_content=doc.page_content,
                            metadata={**doc.metadata, "retrieval": DEFINITION}))
    return out
