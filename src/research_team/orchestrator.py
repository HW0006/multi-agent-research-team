"""The orchestrator: plain code that decides who runs when.

plan -> research (parallel) -> ground-check -> critic -> [research gaps -> critic]* -> write -> citation-check
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field

from .agents import CRITIC, PLANNER, RESEARCHER, WRITER, Role
from .backends import Backend
from .types import AgentCall, Finding, Reply, Source

# Claude Opus 5.5 list prices; web search is billed per search. Used for the cost estimate only.
PRICE_IN, PRICE_OUT, PRICE_SEARCH = 4 / 1e6, 20 / 1e6, 10 / 1000


def _canon(url: str) -> str:
    return url.strip().lower().rstrip("/").removeprefix("https://").removeprefix("http://").removeprefix("www.")


@dataclass
class RunResult:
    question: str
    report: str
    sub_questions: list[str]
    findings: list[Finding]
    sources: list[Source]
    rounds: int
    critic_issues: list[str]
    warnings: list[str] = field(default_factory=list)
    trace: list[AgentCall] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return sum(c.usage.input_tokens * PRICE_IN + c.usage.output_tokens * PRICE_OUT
                   + c.usage.web_searches * PRICE_SEARCH for c in self.trace)


class ResearchTeam:
    def __init__(self, backend: Backend, max_rounds: int = 2, max_parallel: int = 4, max_sub_questions: int = 4):
        self.backend = backend
        self.max_rounds = max_rounds
        self.sem = asyncio.Semaphore(max_parallel)
        self.max_sub_questions = max_sub_questions
        self.trace: list[AgentCall] = []
        self.warnings: list[str] = []
        self._t0 = time.perf_counter()

    async def _call(self, role: Role, payload: dict, label: str = "") -> Reply:
        async with self.sem:
            start = time.perf_counter()
            reply = await self.backend.call(role, payload)
            self.trace.append(AgentCall(role.name, label, start - self._t0, time.perf_counter() - start, reply.usage))
            return reply

    async def _research(self, question: str, sub_question: str) -> tuple[list[Finding], list[Source]]:
        reply = await self._call(RESEARCHER, {"question": question, "sub_question": sub_question}, sub_question)
        seen = {_canon(s.url) for s in reply.sources}
        kept = []
        for f in reply.data["findings"]:
            if _canon(f["source_url"]) in seen:
                kept.append(Finding(sub_question, f["claim"], f["source_url"], f.get("quote", "")))
            else:  # the model cited a page its tools never returned: drop it
                self.warnings.append(f"Dropped ungrounded finding ({f['source_url']}): {f['claim'][:80]}")
        return kept, reply.sources

    async def _research_all(self, question: str, sub_questions: list[str]) -> list[Finding]:
        results = await asyncio.gather(*(self._research(question, sq) for sq in sub_questions))
        return [f for found, _ in results for f in found]

    async def run(self, question: str) -> RunResult:
        self._t0 = time.perf_counter()
        plan = await self._call(PLANNER, {"question": question, "max_sub_questions": self.max_sub_questions})
        sub_questions = plan.data["sub_questions"][: self.max_sub_questions]

        findings = await self._research_all(question, sub_questions)
        rounds, issues = 1, []
        while True:
            review = await self._call(CRITIC, {
                "question": question,
                "sub_questions_researched": sub_questions,
                "findings": [{"sub_question": f.sub_question, "claim": f.claim, "source_url": f.source_url} for f in findings],
                "round": rounds, "max_rounds": self.max_rounds,
            }, f"round {rounds}")
            issues = review.data["issues"]
            done = {s.lower() for s in sub_questions}
            gaps = [g for g in review.data["gaps"] if g.lower() not in done][:2]
            if review.data["verdict"] == "approve" or not gaps or rounds >= self.max_rounds:
                break
            sub_questions += gaps
            findings += await self._research_all(question, gaps)
            rounds += 1

        # Number each cited page once, in first-use order.
        sources: list[Source] = []
        index: dict[str, int] = {}
        for f in findings:
            key = _canon(f.source_url)
            if key not in index:
                sources.append(Source(f.source_url))
                index[key] = len(sources)
        written = await self._call(WRITER, {
            "question": question,
            "sources": [{"n": i + 1, "url": s.url} for i, s in enumerate(sources)],
            "findings": [{"sub_question": f.sub_question, "claim": f.claim, "source": index[_canon(f.source_url)]} for f in findings],
            "open_issues": issues,
        })
        body = written.data["report_markdown"]
        bad = sorted({int(n) for n in re.findall(r"\[(\d+)\]", body) if not 1 <= int(n) <= len(sources)})
        if bad:
            self.warnings.append(f"Report cites sources that do not exist: {bad}")
        if not findings:
            self.warnings.append("No grounded findings; the report has nothing to cite.")
        report = body.rstrip() + "\n\n## Sources\n" + "\n".join(f"{i + 1}. {s.url}" for i, s in enumerate(sources)) + "\n"

        return RunResult(question, report, sub_questions, findings, sources, rounds, issues, self.warnings, self.trace)
