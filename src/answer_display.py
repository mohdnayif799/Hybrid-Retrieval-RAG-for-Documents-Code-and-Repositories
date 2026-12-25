"""
Answer and document text made safe to show with st.markdown.

Streamlit draws a markdown image by loading its address in the visitor's
browser. An answer can repeat text from a document, so a document (or an
instruction hidden in one) could make the browser call any server, with
whatever the address carries. Nothing this app shows needs an image, so none
is drawn.
"""

from __future__ import annotations

import re

_IMAGE_START = re.compile(r"!(?=\[)")
_BLANK_LINE = re.compile(r"\n[ \t]*\n")


def without_images(text: str) -> str:
    """
    ``text`` with no markdown image left in it: ``![a](url)`` becomes
    ``! [a](url)``, which is drawn as a plain link.

    Works on the raw characters and does not try to tell code from prose:
    text can be written so that a scanner takes it for code while the browser
    draws an image. Instead, only a ``![`` that could start an image is
    changed. An image needs a later ``](`` in the same paragraph, or a link
    definition (``]:``) somewhere, so code such as ``vec![1, 2]``,
    ``#![allow(x)]`` or ``if (![1, 2].includes(x))`` is normally shown as is.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    has_definition = "]:" in text

    def fix(match: re.Match) -> str:
        if has_definition:
            return "! "
        end = _BLANK_LINE.search(text, match.end())
        paragraph = text[match.end():end.start() if end else len(text)]
        return "! " if "](" in paragraph else "!"

    return _IMAGE_START.sub(fix, text)
