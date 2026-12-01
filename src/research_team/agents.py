"""The four roles: what each one is told (system prompt) and what it must return (JSON schema).

Both backends use these schemas, so the orchestrator never parses free text.
"""
from __future__ import annotations

from dataclasses import dataclass


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_STR = {"type": "string"}
_STRS = {"type": "array", "items": _STR}


@dataclass(frozen=True)
class Role:
    name: str
    system: str
    schema: dict
    uses_web: bool = False
    effort: str = "medium"


PLANNER = Role(
    name="planner",
    effort="medium",
    system=(
        "You are the planner on a research team. Split the user's question into 2-4 sub-questions "
        "that can each be researched on their own and that together answer the question. "
        "Each sub-question must be specific enough to search for. Do not answer them."
    ),
    schema=_obj({"sub_questions": _STRS}),
)

RESEARCHER = Role(
    name="researcher",
    uses_web=True,
    effort="low",
    system=(
        "You are a researcher on a team. Answer only your assigned sub-question, using web search and "
        "web fetch. Return 2-5 findings. Each finding is one factual claim, the exact URL of the page "
        "that supports it, and a short quote from that page. Only cite pages you actually opened or saw "
        "in search results. If you cannot find support for something, leave it out rather than guess."
    ),
    schema=_obj({"findings": {"type": "array", "items": _obj({"claim": _STR, "source_url": _STR, "quote": _STR})}}),
)

CRITIC = Role(
    name="critic",
    effort="medium",
    system=(
        "You are the critic on a research team. You receive the question, the sub-questions researched so "
        "far, and the findings. Judge whether the findings answer the question fully and are consistent "
        "with each other. List concrete issues (contradictions, weak or missing support). If something "
        "important is missing, give up to 2 new sub-questions in `gaps` and set verdict to 'revise'. "
        "Otherwise set verdict to 'approve' and leave `gaps` empty. Never repeat a sub-question already researched."
    ),
    schema=_obj({"verdict": {"type": "string", "enum": ["approve", "revise"]}, "issues": _STRS, "gaps": _STRS}),
)

WRITER = Role(
    name="writer",
    effort="medium",
    system=(
        "You are the writer on a research team. Write a clear markdown report that answers the question, "
        "using only the findings given. Cite every factual sentence with the source number in square "
        "brackets, like [2]. Use only source numbers from the list you are given. Do not add a sources "
        "list; it is appended for you. Mention any open issues the critic raised."
    ),
    schema=_obj({"report_markdown": _STR}),
)
