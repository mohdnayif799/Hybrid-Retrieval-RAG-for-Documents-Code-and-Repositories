"""No markdown image survives: Streamlit would load it from the internet."""

import pytest

from src.answer_display import without_images

URL = "http://img.example/x.png"

IMAGES = {
    "inline": f"![a]({URL})",
    "title": f'![a]({URL} "t")',
    "angle brackets": f"![a](<{URL}>)",
    "protocol-relative": "![a](//img.example/x.png)",
    "inside a link": f"[![a]({URL})](http://y.example)",
    "over several lines": f"![a\nb](\n{URL}\n)",
    "brackets in the text": f"![a [b] c]({URL})",
    "escaped backslash": f"\\\\![a]({URL})",
    "table": f"|a|\n|-|\n|![a]({URL})|",
    "colour directive": f':red[![a]({URL})]',
    "reference": f"![a][r]\n\n[r]: {URL}",
    "shortcut reference": f"![r]\n\n[r]: {URL}",
    "reference with CR line ends": f"![r]\r\r[r]: {URL}",
    "unclosed code span": f"`x ![a]({URL})",
    "after a fence that a list ends": f"- x\n\n  ```\n![a]({URL})\n",
    "fence inside a math block": f"$$\n```\n$$\n![a]({URL})\n```",
}


@pytest.mark.parametrize("text", IMAGES.values(), ids=IMAGES.keys())
def test_no_image_is_left(text):
    out = without_images(text)
    assert "![" not in out
    # Only a space is added: the text and the address stay readable.
    assert out.replace("! [", "![") == text.replace("\r", "\n")


@pytest.mark.parametrize("text", [
    "Plain text, a [link](http://x.example) and `code`!",
    "```rust\nlet v = vec![1, 2];\n#![allow(dead_code)]\n```",
    "```js\nif (![1, 2].includes(x)) { y(); }\n```",
    "Use `vec![0; 3]`.\n\nSee [the docs](http://x.example).",
    "Wait! [a](http://x.example)",
    "",
])
def test_everything_else_is_unchanged(text):
    assert without_images(text) == text


def test_it_is_safe_to_apply_twice():
    once = without_images(IMAGES["inline"])
    assert without_images(once) == once
