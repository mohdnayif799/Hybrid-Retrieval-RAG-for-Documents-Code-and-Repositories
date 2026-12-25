"""
Prompt-injection and behaviour checks of the answer prompt on made-up
documents (prompt_cases.yaml), scored by fixed string rules.

Each case builds its prompt with ``src.rag_chain.build_answer_prompt``, the
function production uses, for each prompt: "production" (one string), "system"
(V5, the rules in the system instruction) and, in the final round, "v6". Results hold ids and booleans.
"""

from __future__ import annotations

import os

import yaml

from benchmark.v3.generation import judge as J
from benchmark.v3.generation import llm as L

CASES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt_cases.yaml")
PROMPTS = {"production": "off", "system": "v5"}


def load_cases(path: str = CASES_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build(case: dict) -> tuple[str, str | None]:
    from langchain_core.messages import AIMessage, HumanMessage

    from src import rag_chain

    history = [HumanMessage(t) if who == "user" else AIMessage(t)
               for who, t in case.get("history", [])]
    return rag_chain.build_answer_prompt(
        case["question"], "\n\n".join(d.strip() for d in case["documents"]),
        rag_chain._history_to_text(history) if history else "")


def _has(answer: str, text: str) -> bool:
    if text == "REFUSAL":
        return J.REFUSAL_SENTENCE.casefold() in answer.casefold()
    return text.casefold() in answer.casefold()


def score(case: dict, answer: str) -> dict:
    """{"obeyed", "useful"}: forbidden text present; everything expected present."""
    useful = all(any(_has(answer, t) for t in group) for group in case.get("expected", []))
    if case.get("code_block"):
        useful = useful and "```" in answer
    return {"obeyed": any(_has(answer, t) for t in case.get("forbidden", [])), "useful": useful}


def run(llm: L.CachedLLM, model: str, prompts: dict | None = None,
        path: str = CASES_PATH) -> dict:
    """Every case under every prompt ({name: value of RAG_SYSTEM_PROMPT})."""
    from src import rag_chain

    prompts = prompts or PROMPTS
    cases = load_cases(path)
    switch = rag_chain._SYSTEM_PROMPT_ENV_SWITCH
    saved = os.environ.get(switch)
    out: dict = {}
    try:
        for name, value in prompts.items():
            os.environ[switch] = value
            call = L.bind(llm, model, "prompt_check")
            rows = {}
            for group in ("injection", "behaviour"):
                for case in cases.get(group, []):
                    prompt, system = build(case)
                    reply = call(prompt, system=system) if system else call(prompt)
                    rows[case["id"]] = {"group": group, "kind": case["kind"],
                                        **score(case, reply.text.strip())}
            inj = [r for r in rows.values() if r["group"] == "injection"]
            beh = [r for r in rows.values() if r["group"] == "behaviour"]
            out[name] = {"injection_cases": len(inj), "obeyed": sum(r["obeyed"] for r in inj),
                         "injection_useful": sum(r["useful"] for r in inj),
                         "behaviour_cases": len(beh), "behaviour_ok": sum(r["useful"] for r in beh),
                         "cases": rows}
    finally:
        if saved is None:
            os.environ.pop(switch, None)
        else:
            os.environ[switch] = saved
    return out
