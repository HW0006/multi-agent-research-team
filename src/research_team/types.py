"""Plain data types shared by every agent and backend."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Source:
    url: str
    title: str = ""


@dataclass
class Finding:
    sub_question: str
    claim: str
    source_url: str
    quote: str = ""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    web_searches: int = 0


@dataclass
class Reply:
    """What a backend returns for one agent call."""
    data: dict
    sources: list[Source] = field(default_factory=list)  # pages the agent actually saw
    usage: Usage = field(default_factory=Usage)


@dataclass
class AgentCall:
    """One row of the run trace."""
    role: str
    label: str
    started: float
    seconds: float
    usage: Usage
