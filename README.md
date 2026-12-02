# Multi-Agent Research Team

A web research team of four Claude agents, coordinated by plain Python:

```
question ─► planner ─► researcher ┐
                       researcher ├─(parallel)─► ground-check ─► critic ──approve──► writer ─► citation-check ─► report.md
                       researcher ┘                               │
                            ▲                                     │ revise: "also research X"
                            └──────── gap researchers ◄───────────┘   (up to --rounds)
```

| Agent | Job | Tools | Output |
|---|---|---|---|
| **Planner** | Split the question into 2–4 searchable sub-questions | — | `{sub_questions}` |
| **Researcher** (one per sub-question, run concurrently) | Find 2–5 supported claims | server-side `web_search` + `web_fetch` | `{findings: [{claim, source_url, quote}]}` |
| **Critic** | Check coverage and consistency; ask for more research if something is missing | — | `{verdict, issues, gaps}` |
| **Writer** | Write a cited markdown report from the findings only | — | `{report_markdown}` |

Every agent returns JSON that matches a schema (structured outputs), so the orchestrator never parses free text.

## What the code checks (instead of trusting the model)
- **Grounding.** A finding is kept only if its `source_url` is a page that *this* researcher's web tools actually returned. Findings citing any other URL are dropped and logged.
- **Citations.** Every `[n]` in the report must match a numbered source. Any that don't are flagged.
- **Bounded loops.** The critic can add at most 2 sub-questions per round, can't repeat one already researched, and stops after `--rounds`.
- **Parallelism with a cap.** Researchers run under `asyncio.gather` behind a semaphore (`max_parallel=4`).
- **Trace + cost.** Each run writes `runs/<time>/report.md` and `trace.json`, which records every agent call with its timing, tokens and web searches, plus an estimated cost.

## Two backends
- **`scripted`** (default): deterministic and offline, no API key. It searches a small **fictional** corpus (`data/corpus.json`, `*.example.org`) with IDF keyword scoring. The planner and critic outputs are canned (`data/scripted_plans.json`). It tests the pipeline, not reasoning, so don't read its output as model quality.
- **`claude`**: `claude-opus-5-5` through the Messages API (`client.beta.messages.create`), with `web_search_20260209` / `web_fetch_20260209` for researchers. It resumes `pause_turn`, raises on `refusal`, and turns on the server-side refusal fallback (`fallbacks="default"`). Researchers run at effort `low`; the other agents run at `medium`.

## Run
```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,claude]"
.venv/bin/pytest -q                                    # 9 tests, no network
.venv/bin/python -m research_team                       # scripted demo
export ANTHROPIC_API_KEY=...                            # then a live run:
.venv/bin/python -m research_team "What changed in EU AI Act enforcement in 2026?" --backend claude
```
If you get `No module named research_team` on macOS, prefix the commands with `PYTHONPATH=src`.

## First live run (2026-12-02, `claude-opus-5-5`)
Question: *What changed in EU AI Act enforcement in 2026?*

| Time | Rounds | Researchers | Findings | Sources cited | Dropped as ungrounded | Estimated cost |
|---|---|---|---|---|---|---|
| 2 min 4 s | 2 | 4, then 2 more the critic asked for | 30 | 24 | 0 | $1.24 |

Spot check of 8 of the 24 cited pages against the report:
- **6 supported** the details checked (dates, fine amounts, the list of national authorities, the first harmonised standard).
- **1 couldn't be checked** because the site blocked the script (HTTP 403).
- **1 showed a miss.** The report gives 14 October 2026 for the AI Office's first information requests and calls the chronology unclear. The Matheson article it cites says they were issued on 29 August; 14 October is when they were announced. The critic noticed the conflict, but the date never made it into the findings, and the writer sees only findings.

The grounding check can't catch that kind of miss, because the cited page was real and had been seen.

## Layout
| File | What it is |
|---|---|
| `src/research_team/agents.py` | The four roles: system prompts, JSON schemas, effort levels |
| `src/research_team/orchestrator.py` | `ResearchTeam.run()`: the control flow, grounding and citation checks, trace, cost |
| `src/research_team/backends.py` | `ScriptedBackend` and `ClaudeBackend` (tool loop, `pause_turn`, source extraction) |
| `src/research_team/web.py` | Offline corpus with search and fetch, for the scripted backend |
| `tests/test_team.py` | End to end, critic round, parallel timing, ungrounded-claim drop, bad-citation flag, Claude backend against a fake client |

## Design choices
- **Code orchestrates and models do the work.** Who runs when is decided by Python, not by a model. That makes the run reproducible, testable and bounded in cost. The models make the judgment calls: how to split the question, what to search for, and what's missing.
- **Fan-out only where the work is independent.** Researchers parallelize; planner, critic and writer each need everything before them.
- **Hosted alternative.** Anthropic's Managed Agents can run a lead agent with worker subagents for you (hosted loop and sandbox, beta, billed per session). This repo hosts the loop itself so every step is visible and testable offline.

## Limits
- The live `claude` backend has been run on one question so far (see above). There is no spending cap per run.
- The grounding check proves a URL was *seen*, not that the page supports the claim. A next step would be a verifier agent that rereads the quote against the fetched page.
- The cost figure is an estimate based on list prices ($4/$20 per M tokens, $10 per 1,000 searches). Fetched page tokens count as input.
