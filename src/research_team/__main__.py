"""CLI: python -m research_team "your question" [--backend scripted|claude]"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path

from .backends import ClaudeBackend, ScriptedBackend
from .orchestrator import ResearchTeam


def main() -> None:
    ap = argparse.ArgumentParser(prog="research_team")
    ap.add_argument("question", nargs="?", default="Are heat pumps worth it in a cold climate?")
    ap.add_argument("--backend", choices=["scripted", "claude"], default="scripted")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--rounds", type=int, default=2, help="max research rounds (critic can ask for more)")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()

    backend = ClaudeBackend(model=a.model) if a.backend == "claude" else ScriptedBackend()
    result = asyncio.run(ResearchTeam(backend, max_rounds=a.rounds).run(a.question))

    out = Path(a.out) / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(result.report)
    (out / "trace.json").write_text(json.dumps({
        "question": result.question, "backend": a.backend, "rounds": result.rounds,
        "sub_questions": result.sub_questions, "warnings": result.warnings,
        "critic_issues": result.critic_issues, "cost_usd": round(result.cost_usd, 4),
        "calls": [asdict(c) for c in result.trace],
    }, indent=2))

    print(result.report)
    print("─" * 60)
    for c in result.trace:
        print(f"{c.started:6.2f}s  {c.role:<10} {c.seconds:5.2f}s  {c.label[:60]}")
    label = "projected" if a.backend == "scripted" else "estimated"
    print(f"rounds={result.rounds}  findings={len(result.findings)}  sources={len(result.sources)}  "
          f"cost≈${result.cost_usd:.4f} ({label})")
    for w in result.warnings:
        print("WARNING:", w)
    print(f"saved → {out}/")


if __name__ == "__main__":
    main()
