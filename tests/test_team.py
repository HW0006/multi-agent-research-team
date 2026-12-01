import asyncio
import re
import time
from types import SimpleNamespace as NS

import pytest

from research_team import ResearchTeam, ScriptedBackend
from research_team.agents import RESEARCHER
from research_team.backends import ClaudeBackend, extract_sources
from research_team.types import Reply, Source
from research_team.web import OfflineWeb

Q = "Are heat pumps worth it in a cold climate?"


def run(team, q=Q):
    return asyncio.run(team.run(q))


def test_end_to_end_scripted():
    r = run(ResearchTeam(ScriptedBackend()))
    roles = [c.role for c in r.trace]
    assert roles[0] == "planner" and roles[-1] == "writer"
    assert roles.count("researcher") == 4 and roles.count("critic") == 2  # critic asked for one more round
    assert r.rounds == 2
    assert "snowy" in r.sub_questions[-1]
    assert r.warnings == []
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", r.report)}
    assert cited and cited <= set(range(1, len(r.sources) + 1))
    assert "garden-notes" not in r.report  # irrelevant page never cited


def test_max_rounds_one_skips_followup():
    r = run(ResearchTeam(ScriptedBackend(), max_rounds=1))
    assert r.rounds == 1 and [c.role for c in r.trace].count("critic") == 1


def test_researchers_run_in_parallel():
    delay = 0.2
    team = ResearchTeam(ScriptedBackend(delay=delay), max_rounds=1)
    t = time.perf_counter()
    r = run(team)
    elapsed = time.perf_counter() - t
    # planner + 3 researchers + critic + writer = 6 calls; serial would take 6 * delay
    assert len(r.trace) == 6
    assert elapsed < 4.5 * delay


class FakeBackend(ScriptedBackend):
    """Scripted, but lets a test override one role's reply."""
    def __init__(self, overrides):
        super().__init__()
        self.overrides = overrides

    async def call(self, role, payload):
        if role.name in self.overrides:
            return self.overrides[role.name](payload)
        return await super().call(role, payload)


def test_ungrounded_finding_is_dropped():
    def researcher(p):
        return Reply({"findings": [
            {"claim": "real", "source_url": "https://a.example/x", "quote": ""},
            {"claim": "made up", "source_url": "https://never-fetched.example/", "quote": ""},
        ]}, sources=[Source("https://a.example/x/")])
    r = run(ResearchTeam(FakeBackend({"researcher": researcher}), max_rounds=1))
    assert {f.claim for f in r.findings} == {"real"}
    assert any("never-fetched" in w for w in r.warnings)


def test_bad_citation_is_flagged():
    r = run(ResearchTeam(FakeBackend({"writer": lambda p: Reply({"report_markdown": "Claim [1]. Fake [99]."})})))
    assert any("[99]" in w for w in r.warnings)


def test_offline_search_ranks_relevant_page_first():
    hits = OfflineWeb().search("heat pump maintenance snow", k=3)
    assert hits[0].url.endswith("heat-pump-maintenance-snow")


# ---- Claude backend, with a fake client (no network) ----------------------------------

def _resp(stop, content, searches=0):
    return NS(stop_reason=stop, stop_details=None, content=content,
              usage=NS(input_tokens=100, output_tokens=50, server_tool_use=NS(web_search_requests=searches)))


def test_extract_sources_handles_results_and_errors():
    content = [
        NS(type="web_search_tool_result", content=[NS(url="https://a.example", title="A"), NS(url="https://b.example", title="B")]),
        NS(type="web_search_tool_result", content=NS(type="web_search_tool_result_error", error_code="max_uses_exceeded")),
        NS(type="web_fetch_tool_result", content=NS(url="https://c.example")),
        NS(type="text", text="hi"),
    ]
    assert [s.url for s in extract_sources(content)] == ["https://a.example", "https://b.example", "https://c.example"]


def test_claude_backend_resumes_pause_turn_and_parses_json():
    calls = []

    async def create(**kw):
        calls.append(kw)
        if len(calls) == 1:
            return _resp("pause_turn", [NS(type="web_search_tool_result", content=[NS(url="https://a.example", title="A")])], 1)
        return _resp("end_turn", [NS(type="text", text='{"findings": [{"claim": "c", "source_url": "https://a.example", "quote": "q"}]}')], 1)

    client = NS(beta=NS(messages=NS(create=create)))
    reply = asyncio.run(ClaudeBackend(client=client).call(RESEARCHER, {"sub_question": "x"}))
    assert len(calls) == 2 and calls[1]["messages"][-1]["role"] == "assistant"
    assert calls[0]["model"] == "claude-opus-5-5" and calls[0]["tools"][0]["type"] == "web_search_20260209"
    assert reply.data["findings"][0]["claim"] == "c"
    assert reply.sources == [Source("https://a.example", "A")]
    assert reply.usage.web_searches == 2 and reply.usage.input_tokens == 200


def test_claude_backend_raises_on_refusal():
    async def create(**kw):
        return _resp("refusal", [])
    client = NS(beta=NS(messages=NS(create=create)))
    with pytest.raises(RuntimeError, match="refused"):
        asyncio.run(ClaudeBackend(client=client).call(RESEARCHER, {}))
