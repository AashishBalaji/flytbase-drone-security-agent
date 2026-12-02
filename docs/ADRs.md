# Architecture Decision Records

Each ADR is referenced by number in inline code comments at the point
where the decision actually bites. This file is the long-form version
of those comments — the reasoning, the alternative considered, and
what would make us revisit the decision.

---

## ADR-001: Tiered perception (cheap filter → expensive VLM only on trigger)

**Decision:** Every frame first passes through `tier1_filter.is_worth_analyzing()`,
a near-zero-cost pixel-difference check against the known background. Only
frames that pass are sent to the VLM (`vlm.describe()`).

**Why:** A VLM call is the single most expensive step in the pipeline (hundreds
of ms to seconds per frame even on a small edge model). Running it on every
frame — most of which show an empty scene — doesn't scale to a real multi-camera
drone fleet. This mirrors the tiered-perception pattern from two of my own
prior projects (edge-filter-then-VLM for fleet safety events, and CLIP+FAISS
retrieval for dashcam video): cheap, deterministic signal does the bulk
rejection; the expensive model is reserved for frames that actually contain
something.

**Alternative considered:** Run the VLM on every frame unconditionally.
Simpler, but doesn't scale and wastes compute on empty frames — rejected.

**Revisit when:** the cheap filter's false-negative rate (missing a frame
that did contain something) becomes measurable against real footage; at
that point Tier-1 itself would need a lightweight learned model rather
than a fixed pixel-diff heuristic.

---

## ADR-002: Moondream2 as the VLM, with a deterministic heuristic fallback

**Decision:** `vlm.py` defines a `VLMBackend` interface with two implementations:
`MoondreamVLMBackend` (small, ~1.8B param, open-weight, CPU-runnable edge VLM)
and `HeuristicVLMBackend` (a deterministic pixel-color classifier). A single
swap point, `get_default_backend(prefer_real=True)`, tries Moondream2 and
falls back to the heuristic on any exception.

**Why Moondream2:** it's open-weight, small enough to run on CPU (relevant
for an actual drone/edge deployment), and designed for exactly this kind
of "describe what's in this image" task.

**Why the fallback matters — this is not a hypothetical risk, it materialized
during the build:** Moondream2's `trust_remote_code=True` custom modeling
code is pinned to a `transformers` API shape from its August 2024 revision.
In this build environment (`transformers` 5.25.0, Python 3.13), loading it
throws `AttributeError: 'PhiConfig' object has no attribute 'pad_token_id'`
— a breaking change in `transformers`' config internals since that revision.
Pinning `transformers` back to a compatible 4.44.x release was attempted and
failed for an unrelated reason: that version's `tokenizers` dependency has
no prebuilt wheel for Python 3.13 and fails to build from source (`tokenizers`'
Rust bindings require a PyO3 version that doesn't yet support 3.13).
This is a real, present-day dependency-compatibility wall, not a contrived
example — and it's exactly why the architecture never hard-depends on one
VLM loading successfully. `get_default_backend()` catches it and the system
runs the identical pipeline, contracts, rules, and alert logic against the
heuristic backend instead. The eval harness (`eval/run_eval.py`) reports
which backend actually ran, so this is a documented, visible trade-off, not
a silent degradation.

**Alternative considered:** a hosted VLM API (GPT-4V / Claude vision / Gemini).
Rejected for this assignment specifically because the brief calls for a
runnable local prototype, and because an edge-deployable model is the more
honest answer to "how would this work on an actual drone with inconsistent
connectivity."

**Revisit when:** deploying in an environment with a `transformers` version
contemporaneous with Moondream2's revision (e.g. pin both in a dedicated venv
or container rather than this sandbox's shared environment), or when
upgrading to a newer Moondream release with current `transformers` support.

---

## ADR-003: A simple dwell-time counter instead of a full CEP engine

**Decision:** `state_tracker.py` implements a small, explicit `StateTracker`
class — a dict keyed by `(zone, object_type)` tracking first-seen/last-seen
timestamps and visit counts — rather than adopting a general-purpose Complex
Event Processing (CEP) engine (e.g. Esper-style windowed stream processing).

**Why:** the assignment's actual temporal-reasoning requirements (loitering
duration, repeat-visit counting, after-hours detection) are a small, fixed
set of patterns. A CEP engine is built for arbitrary, composable temporal
queries across high-volume streams — real capability, but it is infrastructure
the assignment doesn't ask for, and it would obscure the reasoning behind a
generic rule-definition language instead of showing it directly in code.

**This is a stated scope trade-off, not an oversight:** at real fleet scale
with dozens of rule types and cross-drone correlation, a CEP engine (or a
stream-processing framework with windowed aggregation) is the right call —
named explicitly in `docs/scaling.md` as the natural next step, not silently
deferred.

**Alternative considered:** Esper / Flink CEP / a custom rule-DSL. Rejected
for this prototype as solving a problem one order of magnitude bigger than
what's being asked, at the cost of transparency.

---

## ADR-004: Unifying the adaptive baseline with the human-correction loop

**Decision:** `baseline_tracker.py`'s `BaselineTracker` learns a per-(zone, hour)
expected-count range from rolling history, and exposes `apply_correction()`
so that when a human marks a flagged event as normal, that correction is fed
directly back into the same history the tracker learns from — not stored as
a separate "exceptions list" that the tracker never actually consults.

**Why:** these started as two separate ideas (an adaptive baseline, and a
"human can correct a false positive") before a deliberate second pass caught
that keeping them separate meant the correction had no effect on future
behavior — a cosmetic feedback button, not a learning system. Unifying them
means a single correction visibly narrows (or widens) what the system
considers normal for that zone/hour the next time a similar event occurs —
which is also the basis for the "flag → correct → replay → no longer flags"
moment in the demo script.

**Alternative considered:** a separate allow-list of corrected events, checked
before the baseline logic runs. Rejected — it suppresses the symptom for that
one case without changing the system's model of normal, so it wouldn't
generalize to a similar-but-not-identical future event.

---

## ADR-005: Chroma with text embeddings, not full CLIP image embeddings

**Decision:** `indexer.py` indexes the VLM-generated *caption text* into Chroma
using its default sentence-transformer text embeddings, enabling semantic
query ("show me trucks near the gate after hours") over the event log.

**Why:** the assignment's frame-indexing requirement is about queryability by
time and object/content, which captioned text + metadata filtering satisfies
directly, with zero extra infrastructure (no separate image-embedding model,
no vector index keyed on raw pixels).

**What this leaves on the table:** a true CLIP-image-embedding index would
support image-to-image query ("find frames that look like this one") and
would be more robust to captions that miss visual detail the caption didn't
mention. That's the natural scaling path once there's a reason to search by
visual similarity rather than described content — named in `docs/scaling.md`,
not built here.

---

## ADR-006: a real LLM-agent path and a deterministic fallback, same decision contract

**Decision:** `alert_agent.py`'s `AlertAgent` checks for `OPENAI_API_KEY` or
`ANTHROPIC_API_KEY` in the environment. When present, `src/llm_agent.py`
drives the decision through a genuine LangChain tool-calling agent (built
on `langchain.agents.create_agent`, the current LangGraph-based agent API
in LangChain 1.x — not the deprecated `AgentExecutor`/
`create_tool_calling_agent` classic-chains API `langchain_classic` keeps
around for backward compatibility). The LLM is handed four tools
(`request_verification_pass`, `check_restricted_zone`, `check_loitering`,
`check_after_hours`) and genuinely chooses which to call and when to stop;
each tool returns a trustworthy typed result into a shared context dict,
so the final `AlertEvent` is always built from real tool output, never
parsed out of the LLM's own prose. When no key is present, a deterministic
`_decide_deterministic()` method implements the identical contract: same
tools, same reasoning-trace shape, same rule checks, same ability to
trigger re-verification.

**Why both are real, not one real and one stubbed:** demo reliability and
CI reproducibility still matter — a live LLM call depends on network
access and an API key reviewers running this prototype may not have
configured, and introduces nondeterminism into what should be a repeatable
test suite. But a "live path" that only toggles a flag without an actual
tool-calling loop behind it is not a live path; it's a comment. The live
loop is exercised end-to-end in `tests/test_llm_agent.py` against a
scripted fake chat model (`FakeMessagesListChatModel` with `bind_tools`
overridden to return itself unchanged — the base fake model in
`langchain_core` doesn't implement `bind_tools`, which `create_agent`'s
setup requires even though the model's responses are pre-scripted either
way). That validates the actual integration code — how tools are exposed,
how the agent graph parses a tool call, how results map back into the
Pydantic models — without requiring network access or a paid key, the
same reproducibility stance already taken for the VLM layer
(`HeuristicVLMBackend`).

**What's still honestly unverified:** this has never been run against a
*real* model over the network in this environment — no `OPENAI_API_KEY` or
`ANTHROPIC_API_KEY` was available to test with here. The code path is real
and the tool-calling mechanics are genuinely tested; what's untested is
whether a real LLM's actual judgment (not a scripted stand-in) reliably
makes the same correct calls the fake model was scripted to make. Running
`AlertAgent` with a real key set is the way to close that gap.
