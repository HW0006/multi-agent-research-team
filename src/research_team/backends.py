"""Backends turn (role, payload) into a Reply.

- ScriptedBackend: deterministic, offline, no API key. Tests the pipeline, not reasoning.
- ClaudeBackend: Claude via the Messages API, with server-side web search / web fetch for researchers.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Protocol

from .agents import Role
from .types import Reply, Source, Usage
from .web import DATA, OfflineWeb


class Backend(Protocol):
    async def call(self, role: Role, payload: dict) -> Reply: ...


# --------------------------------------------------------------------------- scripted

def _norm(q: str) -> str:
    return " ".join(q.lower().split())


class ScriptedBackend:
    def __init__(self, web: OfflineWeb | None = None, plans_path: Path = DATA / "scripted_plans.json", delay: float = 0.0):
        self.web = web or OfflineWeb()
        self.plans = {_norm(k): v for k, v in json.loads(plans_path.read_text()).items() if not k.startswith("_")}
        self.delay = delay  # simulated latency, used to show researchers run in parallel

    async def call(self, role: Role, payload: dict) -> Reply:
        await asyncio.sleep(self.delay)
        reply = getattr(self, "_" + role.name)(payload)
        # Projected tokens (~4 chars each) so the trace and cost report work offline.
        reply.usage = Usage(input_tokens=len(json.dumps(payload)) // 4, output_tokens=len(json.dumps(reply.data)) // 4,
                            web_searches=1 if role.uses_web else 0)
        return reply

    def _plan_for(self, question: str) -> dict:
        return self.plans.get(_norm(question), {"sub_questions": [question], "critic_gaps": []})

    def _planner(self, p: dict) -> Reply:
        return Reply({"sub_questions": self._plan_for(p["question"])["sub_questions"]})

    def _researcher(self, p: dict) -> Reply:
        seen = self.web.search(p["sub_question"], k=3)
        candidates = []
        for src in seen[:2]:
            for sentence in re.split(r"(?<=\.)\s+", self.web.fetch(src.url)):
                candidates.append((self.web.score(p["sub_question"], sentence), sentence, src.url))
        candidates.sort(key=lambda c: -c[0])
        top = candidates[0][0] if candidates else 0
        # keep the two best sentences that score at least half as well as the best one
        findings = [{"claim": s, "source_url": u, "quote": s} for sc, s, u in candidates[:2] if sc > 0 and sc >= top / 2]
        return Reply({"findings": findings}, sources=seen)

    def _critic(self, p: dict) -> Reply:
        done = {_norm(s) for s in p["sub_questions_researched"]}
        gaps = [g for g in self._plan_for(p["question"])["critic_gaps"] if _norm(g) not in done]
        covered = {f["sub_question"] for f in p["findings"]}
        issues = [f"No supported findings for: {s}" for s in p["sub_questions_researched"] if s not in covered]
        return Reply({"verdict": "revise" if gaps else "approve", "issues": issues, "gaps": gaps})

    def _writer(self, p: dict) -> Reply:
        lines = [f"# {p['question']}", ""]
        by_sq: dict[str, list[dict]] = {}
        for f in p["findings"]:
            by_sq.setdefault(f["sub_question"], []).append(f)
        for sq, fs in by_sq.items():
            lines += [f"## {sq}", *[f"- {f['claim']} [{f['source']}]" for f in fs], ""]
        if p["open_issues"]:
            lines += ["## Open issues", *[f"- {i}" for i in p["open_issues"]], ""]
        return Reply({"report_markdown": "\n".join(lines).rstrip() + "\n"})


# --------------------------------------------------------------------------- Claude

WEB_TOOLS = [
    {"type": "web_search_20260209", "name": "web_search", "max_uses": 5},
    {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 4},
]


class RefusalError(RuntimeError):
    pass


def extract_sources(content) -> list[Source]:
    """Collect every URL that web search / web fetch actually returned in this response."""
    out: list[Source] = []
    for block in content:
        if block.type == "web_search_tool_result" and isinstance(block.content, list):  # error results are objects
            out += [Source(r.url, getattr(r, "title", "") or "") for r in block.content if getattr(r, "url", None)]
        elif block.type == "web_fetch_tool_result" and getattr(block.content, "url", None):
            out.append(Source(block.content.url, ""))
    return out


class ClaudeBackend:
    def __init__(self, model: str = "claude-opus-5-5", client=None, max_resumes: int = 5):
        if client is None:
            from anthropic import AsyncAnthropic
            client = AsyncAnthropic()
        self.client, self.model, self.max_resumes = client, model, max_resumes

    async def call(self, role: Role, payload: dict) -> Reply:
        messages = [{"role": "user", "content": json.dumps(payload, indent=2)}]
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=role.system,
            output_config={"effort": role.effort, "format": {"type": "json_schema", "schema": role.schema}},
            # Server-side refusal fallback: if the model declines, the API re-runs on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if role.uses_web:
            kwargs["tools"] = WEB_TOOLS

        usage, sources = Usage(), []
        for _ in range(self.max_resumes + 1):
            resp = await self.client.beta.messages.create(messages=messages, **kwargs)
            usage.input_tokens += resp.usage.input_tokens
            usage.output_tokens += resp.usage.output_tokens
            stu = getattr(resp.usage, "server_tool_use", None)
            usage.web_searches += getattr(stu, "web_search_requests", 0) or 0
            sources += extract_sources(resp.content)
            if resp.stop_reason == "pause_turn":  # long server-tool turn; send it back to continue
                messages.append({"role": "assistant", "content": resp.content})
                continue
            break
        if resp.stop_reason == "refusal":
            raise RefusalError(f"{role.name} refused: {getattr(resp.stop_details, 'category', None)}")
        if resp.stop_reason == "pause_turn":
            raise RuntimeError(f"{role.name} still paused after {self.max_resumes} resumes")
        text = [b.text for b in resp.content if b.type == "text"][-1]
        return Reply(json.loads(text), sources=sources, usage=usage)
