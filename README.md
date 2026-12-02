# Drone Security Analyst Agent — FlytBase Agentic AI Engineer Assignment

A working prototype that simulates a drone's telemetry + video feed, analyzes
frames for objects/events, cross-checks them against telemetry context,
reasons over time (dwell, repeat visits, learned normal activity), fires
rule-based alerts with an explicit decision trace, and makes the whole
event log queryable by time, object, or free-text meaning.

Run `python demo/scenario_script.py` for the fastest way to see the whole
system work end to end. `demo/make_video.py` runs the same scenario and
automatically renders the submission video (`demo/output/demo_video.mp4`)
with real narration and real pipeline output on every slide — needs `gTTS`
and the `ffmpeg` binary. The full written report is
**[`docs/FlytBase_Assignment_Report.pdf`](docs/FlytBase_Assignment_Report.pdf)**.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest tests/ -v          # 12/12 should pass
python3 demo/scenario_script.py      # full scripted walkthrough
python3 eval/run_eval.py             # quantified accuracy/latency/precision-recall
python3 eval/run_eval.py --real      # same, attempting the real Moondream2 VLM
```

No API keys or GPU required. The default VLM backend is CPU-only.

## What this actually does

1. **Simulates** drone telemetry (`TelemetryPoint`) and video frames
   (`SimulatedFrame`, rendered as small PNGs) across five zones: `main_gate`,
   `warehouse`, `loading_dock`, `server_room`, `north_fence`.
2. **Filters cheaply first.** `tier1_filter.is_worth_analyzing()` rejects
   empty-scene frames before the expensive step ever runs. (ADR-001)
3. **Analyzes with a VLM.** `vlm.py` wraps Moondream2 (small, open-weight,
   CPU-runnable) behind a backend interface, with a deterministic heuristic
   fallback that runs identically if Moondream2 can't load. (ADR-002 —
   see "A real environment risk that materialized," below.)
4. **Cross-validates against telemetry.** The caption's implied zone is
   checked against the telemetry zone; agreement raises confidence,
   disagreement lowers it (`cross_validator.py`).
5. **Tracks state over time.** Dwell time and visit counts per (zone, object)
   via a small explicit tracker, not a full CEP engine (ADR-003).
6. **Requests a second look when unsure.** If confidence is too low to act
   on, the alert agent requests a verification pass — a new, zoomed-in
   synthetic frame, re-analyzed — and this pass can genuinely change the
   outcome, not just rubber-stamp the first guess (`verification.py`,
   tested explicitly in `test_verification_pass_can_flip_outcome`).
7. **Learns what's normal, and updates from correction.** `baseline_tracker.py`
   learns a per-(zone, hour) expected activity range from history; a human
   correction feeds directly back into that history, so the same event
   replayed after a correction is no longer flagged (ADR-004).
8. **Fires alerts with a reasoning trace.** Every `AlertEvent` carries a
   human-readable `reasoning_trace` showing which signals (rule, cross-
   validation, verification) actually drove the decision — not just a
   severity label.
9. **Logs and indexes everything.** SQLite (`event_log.py`) for structured
   queries by time/object/zone; Chroma (`indexer.py`) over caption text for
   semantic queries ("trucks near the main gate after hours").

## Design decisions, trade-offs, and why

The feature-by-feature spec (what's in scope, acceptance criteria, what's
explicitly out of scope) is in **[`docs/feature_spec.md`](docs/feature_spec.md)**.
Human-readable QA test cases (one row per test, in plain English) are in
**[`docs/qa_test_cases.md`](docs/qa_test_cases.md)**.

Full reasoning for every non-obvious choice is in **[`docs/ADRs.md`](docs/ADRs.md)**
— six ADRs, each cross-referenced by number from the code comment at the
point it matters. Short version:

- Tiered perception (cheap filter → VLM only on trigger) instead of running
  the VLM on every frame.
- A small dwell-time counter instead of a general CEP engine — the right
  call for this scope, explicitly not the right call at real fleet scale
  (see `docs/scaling.md`).
- Chroma over caption **text**, not full CLIP image embeddings — simpler,
  zero extra infra, with the image-embedding upgrade path named, not built.
- A deterministic decision path that implements the *same* tool-use contract
  an LLM-driven LangChain agent would (same tools, same reasoning-trace
  shape, same ability to trigger verification) — so the demo and CI are
  reproducible without requiring network access or an API key.

### A real environment risk that materialized — and got genuinely fixed

Moondream2's `trust_remote_code=True` custom modeling code was originally
pinned to its August 2024 revision. Against this environment's
`transformers` 5.25.0, loading that pinned revision threw
`AttributeError: 'PhiConfig' object has no attribute 'pad_token_id'`.
Downgrading `transformers` to a compatible 4.44.x release was tried first
and failed for an unrelated reason: that release's `tokenizers` dependency
has no prebuilt wheel for Python 3.13 and won't build from source. The
actual fix turned out to be simpler: the maintainer shipped a
"fix the issue on latest transformers update" patch after that pinned
revision, so loading the unpinned/latest revision instead
(dropping `revision="2024-08-26"`) loads cleanly against `transformers`
5.25.0 with no dependency downgrade needed. The bug was pinning to a
*stale* revision, not a real version incompatibility.

The `VLMBackend` interface this is wrapped behind (`get_default_backend()`,
falling back to `HeuristicVLMBackend` on any exception) is kept regardless
— a dependency wall like this could recur on a future `transformers`
release — but it's no longer the active path here. Full detail in ADR-002.

## Evaluation (real numbers, not claims)

`eval/run_eval.py` runs both backends against a 10-scenario labeled set and
checks against the thresholds locked in planning:

| Metric | Threshold | Heuristic backend | Moondream2 (real, measured) |
|---|---|---|---|
| Caption accuracy | ≥ 80% | 100% | 40% |
| Mean VLM latency | < 1000ms/frame | ~6-7ms | ~7,400ms (CPU) |
| Alert recall (clean set) | 100% | 100% | 0% |
| False positives (clean set) | 0 | 0 | 0 |

Moondream2 genuinely loads and runs now (see above) — these are its real
numbers on this project's synthetic PIL-rendered frames, not a documented
failure to run it. It misses almost everything, honestly: a photo-trained
VLM describes these frames literally ("a blue rectangle between two gray
vertical bars on a green field") rather than naming "truck" or "person,"
because they're abstract shapes, not photographs. Precision stays perfect
(zero false positives) because it simply doesn't claim to see an object it
isn't sure of, rather than guessing wrong. This is exactly the scenario
the rest of the architecture (rules layer, cross-validation, baseline
tracker) is designed not to fail open on — a low-recall VLM degrades alert
quality visibly, not silently — and it's why "what I'd improve" below leads
with validating against real footage rather than synthetic frames.

## Testing

21 tests across three files, all passing — human-readable write-up of every
one in **[`docs/qa_test_cases.md`](docs/qa_test_cases.md)**. `tests/test_scenarios.py`
(12) and `tests/test_bonus_features.py` (5) run against the heuristic VLM
backend for determinism and CI speed: after-hours alerts, restricted-zone
alerts, loitering, repeat-visit logging (not duplicated), semantic query,
out-of-order timestamp handling, concurrent objects in the same zone (no
state collision), ambiguous frames (logged, not crashed), summarization,
Q&A, and — the two most load-bearing tests — the verification pass actually
flipping an outcome, and a verification pass that *doesn't* flip staying
unflagged (guarding against the "agentic theater" failure mode where a
verification step exists but never changes anything). `tests/test_llm_agent.py`
(4) exercises the real live LLM-agent tool-calling loop (see below) against
a scripted fake model, with no API key or network access needed.

CI: `.github/workflows/test.yml` runs `ruff` + `pytest` on push, using the
lightweight dependency set (no torch/Moondream2 download in CI).

### The live LLM-agent path is real, not just detected

`AlertAgent` checks for `OPENAI_API_KEY`/`ANTHROPIC_API_KEY` and, when one is
present, hands the decision to a genuine LangChain tool-calling agent
(`src/llm_agent.py`, built on `langchain.agents.create_agent` — the current
LangGraph-based API, not the deprecated `AgentExecutor`). The LLM actually
chooses which tools to call (a verification-pass request, then the three
rule checks) and when to stop; every tool returns a trustworthy typed
result into a shared context, so the final `AlertEvent` is always built
from real tool output, never parsed out of the LLM's own prose. With no key
present, `_decide_deterministic()` implements the identical contract — same
tools, same reasoning-trace shape — without needing network access, which
is what the demo and CI actually run on.

**Honestly, what's still unverified:** the tool-calling loop itself is
tested end to end against a scripted fake chat model (`tests/test_llm_agent.py`),
but no `OPENAI_API_KEY`/`ANTHROPIC_API_KEY` was available in this build
environment to run it against a real model over the network. The
integration code is real and tested; a real model's own judgment on when
to call which tool is not. Full detail in ADR-006.

**To run it live:** export `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` and run
anything that builds an `AlertAgent` — `demo/scenario_script.py`, the test
suite, or your own script — no code changes needed. `AlertAgent.__init__`
detects the key automatically and routes every decision through the real
LangChain tool-calling agent instead of `_decide_deterministic()`; the
`reasoning_trace` on each resulting alert will end with
`(decided by a live LLM agent: "...")` so it's visible which path ran. This
wasn't run against a real model here deliberately — it didn't seem right to
spend money on an API key just to produce a demo recording — but the
mechanism is real and one env var away from exercising it.

## AI tool usage in building this

Built with Claude (Anthropic) as a pair-programming collaborator across the
full lifecycle: researching the problem space and existing drone-security
approaches, stress-testing the design against simulated technical/business
review before writing code, generating the module structure and first-draft
implementations of every `src/` file from agreed specs, debugging two real
test failures (traced to a color-threshold bug in the heuristic VLM and a
missing `object_type` update after a verification-pass flip — both root-
caused by writing standalone repro scripts, not guessed at), and debugging
a real Moondream2/`transformers` incompatibility down to its actual cause
(a stale pinned revision, not a true version conflict) by reading the
model's own commit history rather than giving up at the first workaround.
Every design decision in `docs/ADRs.md` reflects a choice made and
justified during that collaboration, not a template filled in.

## Project layout

```
src/            pipeline modules (models, vlm, tier1_filter, state_tracker,
                baseline_tracker, cross_validator, rules, alert_agent,
                llm_agent, verification, event_log, indexer, pipeline,
                frame_generator, summarizer, qa)
tests/          pytest scenario suite
eval/           quantified evaluation harness
demo/           scripted end-to-end demo (source of the submission video)
docs/           ADRs, scaling-seams analysis, architecture diagram
```

## What I'd improve with more time

- Replace the synthetic PIL-rendered frames with real or stock drone
  footage. Moondream2 now genuinely runs (ADR-002), and its real numbers
  on synthetic frames (40% caption accuracy, 0% recall) show it needs
  photographic input to do what it's actually good at — the honest next
  step is footage that lets it, not more synthetic scenarios.
- Run the live LLM-agent path (`src/llm_agent.py`) against a real
  `OPENAI_API_KEY`/`ANTHROPIC_API_KEY`-backed model — the tool-calling
  loop is implemented and tested against a scripted fake model (see "to
  run it live" above), but a real model's own judgment hasn't been
  exercised in this environment.
- Extend the LLM agent beyond the current fixed tool set (verification +
  three rule checks) toward more open-ended reasoning — e.g. letting it
  propose a new rule check or flag an ambiguous case for human review
  rather than only choosing among pre-defined tools.
- Re-run `eval/run_eval.py --real` once real footage is available, to get
  Moondream2 accuracy/latency numbers that reflect its actual operating
  domain rather than this project's placeholder renders.
