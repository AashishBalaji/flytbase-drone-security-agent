# Feature Specification — Drone Security Analyst Agent

## Problem

A security operator reviewing drone footage manually can't keep up with a
real fleet. The system needs to watch simulated telemetry + video on the
operator's behalf, decide what's worth flagging, explain why, and make
everything it saw searchable afterward — without requiring a human to
watch every frame.

## Users

A security operations analyst monitoring one or more drones covering a
site perimeter (gate, warehouse, loading dock, server room, fence line).

## In scope (built)

| # | Feature | Acceptance criteria | Verified by |
|---|---|---|---|
| F1 | Simulate telemetry + video frames | Produces typed `TelemetryPoint` + `SimulatedFrame` objects across 5 named zones, with a known ground-truth object per frame for evaluation | `src/frame_generator.py`; used throughout `tests/` |
| F2 | Cheap pre-filter before expensive analysis | Empty-scene frames are rejected before the VLM runs; filter decision is deterministic and sub-millisecond | `src/tier1_filter.py`; `eval/run_eval.py` latency numbers |
| F3 | Per-frame object/event detection with a caption | Every analyzed frame produces an `object_type`, a natural-language `caption`, and a `confidence` in [0,1] | `src/vlm.py`; `tests/test_scenarios.py::test_truck_at_noon_logged_no_alert` |
| F4 | Cross-check detection against telemetry context | Agreement between telemetry zone and the caption's implied zone adjusts confidence up; disagreement adjusts it down | `src/cross_validator.py` |
| F5 | Temporal reasoning: dwell time and repeat visits | Tracks how long an object has been continuously present per (zone, object_type), and counts distinct visits (gap > 10 min = new visit) | `src/state_tracker.py`; `test_loitering_alert_fires`, `test_repeat_visit_logged_not_duplicated` |
| F6 | Predefined rule-based alerting | Fires on: after-hours presence (outside 06:00–20:00), loitering (>120s dwell), restricted-zone entry (`main_gate`, `server_room`, `north_fence`) | `src/rules.py`; `test_restricted_zone_entry_during_business_hours` |
| F7 | Low-confidence verification pass | When confidence < 0.45, requests a second, zoomed re-analysis of the same event; the revised classification (not just its confidence) is what downstream rules see, and the pass can change the outcome | `src/verification.py`, `src/alert_agent.py`; `test_verification_pass_can_flip_outcome`, `test_verification_pass_confirms_without_flip_still_recorded` |
| F8 | Adaptive "what's normal" baseline, correctable by a human | Learns a per-(zone, hour) expected activity range from history, flags deviations, and widens that range immediately when a human marks a flagged event as normal — so a replayed identical pattern is no longer flagged | `src/baseline_tracker.py`; `test_baseline_flags_off_pattern_activity` |
| F9 | Explainable alerts | Every `AlertEvent` carries a `reasoning_trace` describing which signals (rule, cross-validation, verification) actually drove the decision | `src/alert_agent.py::_build_reasoning_trace` |
| F10 | Structured, queryable event log | Every processed frame (alert or not) is logged with zone/object/time/confidence; queryable by object type or time window | `src/event_log.py`; `test_query_after_midnight` |
| F11 | Frame-by-frame index, queryable by meaning | Caption text is indexed for free-text semantic search ("trucks near the main gate") | `src/indexer.py`; `test_query_returns_truck_events` |
| F12 (bonus) | One-sentence session/video summarization | Produces a single sentence describing observed objects, busiest zone, and alert counts for a given window | `src/summarizer.py`; `tests/test_bonus_features.py::test_summarize_reports_counts_and_alerts` |
| F13 (bonus) | Follow-up Q&A over the event log | Answers alert-count, object-count, most-recent-event, and free-text questions from the real stored data, and says plainly when it can't answer | `src/qa.py`; `tests/test_bonus_features.py` |

| F14 | Live LLM-driven tool-calling agent | When `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` is set, a real LangChain (`create_agent`, LangGraph-based) agent chooses which tools to call — verification pass, then rule checks — rather than fixed `if`/`else` logic; same decision contract, same `AlertEvent` shape | `src/llm_agent.py`; `tests/test_llm_agent.py` (against a scripted fake model — see ADR-006 for what remains unverified against a real model) |

## Explicitly out of scope (named, not silently dropped)

- A general-purpose Complex Event Processing engine for cross-drone/
  cross-site correlation (ADR-003) — today's rules are a fixed, small set.
- Full CLIP image-embedding search (ADR-005) — the index searches caption
  text, not raw pixels.
- Multi-drone/multi-site scaling infrastructure (Postgres, sharded vector
  store, message queue) — named with a migration path in `docs/scaling.md`,
  not built for a single-drone prototype.
- Validating the live LLM-agent path (F14) against a real model over the
  network — no API key was available in the build environment; the
  tool-calling mechanics are genuinely tested against a scripted fake
  model, but real-model judgment is not (ADR-006).

## Non-functional requirements

- **Latency:** sub-second per frame on CPU, no GPU required (measured
  ~6–7ms/frame on the default fallback backend; see `docs/FlytBase_
  Assignment_Report.pdf` §5 for why the primary VLM's numbers aren't in
  this prototype's measured results).
- **Determinism:** the default code path (no LLM API key present) is
  fully deterministic, so the test suite and demo are reproducible without
  network access.
- **Graceful degradation:** if the primary VLM backend fails to load for
  any reason, the system runs identically on a tested fallback rather than
  failing closed.
