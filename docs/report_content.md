# Drone Security Analyst Agent — Assignment Report

**Candidate:** Nishalini Maran — Agentic AI Engineer application, FlytBase
**Date:** December 2026

## 1. Problem understanding, in one paragraph

The brief asks for a prototype that simulates drone telemetry and video,
analyzes frames to log objects/events with context, fires real-time alerts
against rules, and builds a frame-by-frame index queryable by time and
object — with the assessment weighting Experimentation & Innovation (30%)
and Reasoning & Scalability (25%) above raw correctness (25%) and
documentation (20%). That weighting is a signal: a narrowly correct
classifier that never reasons about *when* to trust itself, or *what* to
do when it's unsure, scores lower than a system that is honest about its
own uncertainty and acts on that honesty. That reading shaped every
architectural choice below.

## 2. Assumptions

- No real drone hardware, video feed, or labeled dataset was available —
  telemetry and frames are synthetic (small PIL-rendered scenes with a
  known ground-truth object per frame), generated to exercise specific
  scenarios rather than to look photorealistic.
- "Real-time" is interpreted as per-frame processing fast enough that a
  live feed wouldn't queue up behind it (measured: ~6–7ms/frame on the
  heuristic backend; ~7.4s/frame for Moondream2 on CPU, measured for real
  — see Section 5 — which is why the heuristic/Tier-1 path, not raw VLM
  throughput, is what "real-time" rests on in this design).
- Five zones were assumed as representative of a typical perimeter/site
  layout: `main_gate`, `warehouse`, `loading_dock`, `server_room`,
  `north_fence` — with `main_gate`, `server_room`, and `north_fence`
  treated as access-restricted.
- "Alert rules" were scoped to three concrete, common security patterns
  (after-hours presence, loitering beyond a dwell threshold, restricted-
  zone entry) rather than an open-ended rule engine, since the assignment
  asks for *predefined* rules, not a general rule-authoring system.

## 3. Architecture (see `docs/architecture.svg` / `.png` for the diagram)

Pipeline: telemetry + frame → **Tier-1 filter** (cheap, always-on, rejects
empty scenes before any expensive step runs) → **VLM** (Moondream2, with a
deterministic heuristic fallback) → **cross-validation** against telemetry
→ **state tracking** (dwell time, visit count) → **alert agent** (static
rules + adaptive baseline signal, with a **verification pass** triggered on
low confidence) → **event log** (SQLite) + **semantic index** (Chroma over
caption text), both queryable.

Every pipeline boundary is a typed Pydantic contract (`src/models.py`), not
a raw dict — `DetectionEvent`, `CrossValidation`, `VerificationPass`,
`AlertEvent`, `LogEntry`, `QueryResult`. Six specific design decisions, and
the reasoning behind each, are written up in full in `docs/ADRs.md`:

1. Tiered perception instead of VLM-on-every-frame.
2. Moondream2 with a tested fallback — including a real `transformers`
   version conflict that surfaced during the build, root-caused to a
   stale pinned model revision and genuinely fixed, not just documented
   (detailed in Section 5).
3. A small explicit dwell-counter instead of a general CEP engine —
   deliberately, with the CEP upgrade path named in `docs/scaling.md`.
4. Unifying the adaptive baseline with the human-correction mechanism, so
   a correction actually changes future behavior rather than just
   suppressing one flagged instance.
5. Chroma over caption text rather than full CLIP image embeddings.
6. A real LLM-driven tool-calling agent (`src/llm_agent.py`, used when an
   API key is configured) alongside a deterministic path that implements
   the identical tool-use contract when one isn't — for demo/CI
   reproducibility, not because the live path is a stub (see Section 5
   for what remains genuinely untested about it).

## 4. Why this is agentic, not just a classifier with alerts bolted on

The single mechanism that makes this more than "VLM output → if/else → log"
is the **verification pass**: when the alert agent's confidence in a
detection falls below a threshold (0.45), it doesn't guess and it doesn't
silently drop the frame — it requests a second, synthetically zoomed frame
and re-runs the VLM against it, and if that changes the classification, the
revised classification (not just the confidence number) is what the rules
actually fire against. This is genuinely tested, not asserted: the suite
includes a test (`test_verification_pass_can_flip_outcome`) that fails
unless the verification step actually changes the outcome, and a companion
test (`test_verification_pass_confirms_without_flip_still_recorded`)
guarding against the opposite failure mode — a verification step that
always "confirms" and therefore never earns its keep. Early in the build,
exactly this bug existed: the verification pass flipped the object type in
its output but the code forgot to write that back onto the detection before
the rules ran, so the alert never fired even though the verification
"worked." The test caught it immediately; the root cause and fix are in
Section 6.

The second mechanism is the **adaptive baseline + correction loop**: the
system doesn't just apply fixed thresholds, it learns a per-zone/per-hour
expected range from observed history, flags deviations, and — critically —
lets a human correction actually widen that learned range, so the exact
same pattern replayed afterward is no longer flagged. This is demonstrated
live in the demo (Step 5): six deliveries in an hour is flagged as unusual
the first time, an operator marks it as a scheduled restock, and the
identical pattern replayed immediately afterward is not flagged.

## 5. Results (measured, not claimed)

`eval/run_eval.py` runs both VLM backends against a 10-scenario labeled set
and checks against the thresholds locked during planning:

| Metric | Threshold | Heuristic backend | Moondream2 (real) |
|---|---|---|---|
| Caption accuracy | ≥ 80% | **100%** (10/10) | **40%** (4/10) |
| Mean VLM latency | < 1000 ms/frame | **~6–7 ms** | **~7,400 ms** (CPU) |
| Alert recall (clean set) | 100% | **100%** (5/5 true positives) | **0%** (0/5) |
| False positives (clean set) | 0 | **0** | **0** |

The full test suite (`tests/test_scenarios.py` + `tests/test_bonus_features.py`
+ `tests/test_llm_agent.py`, 21 tests) passes, covering after-hours/
restricted-zone/loitering alerts, repeat-visit logging, semantic query,
out-of-order-timestamp handling, concurrent-object state isolation,
ambiguous-frame handling, both verification-pass outcomes, baseline
anomaly detection, the two bonus features (summarization, Q&A), and the
live LLM-agent's tool-calling loop against a scripted fake model.

**What is measured now, and what it honestly shows:**

Moondream2's real numbers *are* in this table, and getting there was itself
a debugging find worth reporting. It had initially failed to load at all
(`AttributeError: 'PhiConfig' object has no attribute 'pad_token_id'`),
traced to its `trust_remote_code=True` modeling code being pinned to its
August 2024 revision against this environment's much newer `transformers`.
Downgrading `transformers` to match was tried first and failed for an
unrelated reason (no Python 3.13 wheel for the matching `tokenizers`
release). The real fix was checking the model's own commit history: its
maintainer shipped a "fix the issue on latest transformers update" patch
*after* the revision this project had pinned to, so loading the unpinned
latest revision instead loads cleanly — no dependency downgrade needed.
The bug was pinning to a stale revision, not a genuine version conflict.

With it actually running, the numbers above show exactly why the rest of
the architecture never lets the VLM's object label alone drive an alert:
Moondream2, trained on real photographs, describes this project's abstract
PIL-rendered frames literally ("a blue rectangle between two gray vertical
bars on a green field") rather than naming "truck" or "person" — hence 0%
recall, but also 0 false positives, because it never guesses an object
it isn't seeing. That is a finding about synthetic vs. photographic input,
not a failure to integrate the model, and it sharpens item 1 in "what I'd
improve," below: validate against real footage, where Moondream2's
training actually applies. The `VLMBackend` interface and fallback
(ADR-002) are kept regardless, since a dependency wall like the original
one could recur on a future `transformers` release.

Separately, the live LLM-agent path (`src/llm_agent.py`, Section 3's ADR-006)
is real code with a real tool-calling loop — not a detection flag with
nothing behind it — but it has never been exercised against a real model
over the network in this environment: no `OPENAI_API_KEY` or
`ANTHROPIC_API_KEY` was available to test with. The tool-calling
integration itself (how tools are exposed, how the agent parses a call,
how results map back into the Pydantic models) is genuinely tested against
a scripted fake chat model in `tests/test_llm_agent.py`; what a real
model's own judgment would do with the same tools is the part that's
untested.

## 6. AI-tool usage in building this

Built with Claude (Anthropic) as the primary collaborator across the full
lifecycle, used deliberately rather than as a black box:

- **Research phase:** used for deep research into FlytBase's business and
  the assignment's problem space (existing drone-security/VLM approaches,
  their gaps) before any design work began.
- **Design stress-testing:** the architecture was iterated through several
  rounds of structured critique before a line of code was written —
  simulating how a hiring panel, a peer applicant, and an academic rubric
  would independently evaluate the plan, specifically to surface weaknesses
  (the original design was a passive classifier narrated by an LLM, not a
  true agentic system — this is what led directly to the verification-pass
  design in Section 4).
- **Implementation:** Claude generated first-draft implementations of every
  `src/` module from an agreed, reviewed specification — contracts, filters,
  trackers, rules, the agent, storage, and the pipeline wiring — which were
  then run, tested, and iterated, not accepted untested.
- **Debugging:** two real test failures were root-caused by writing
  standalone repro scripts rather than guessing. First, `test_concurrent_
  objects_same_zone_no_state_collision` and `test_verification_pass_can_
  flip_outcome` both failed because the heuristic VLM's foreground-pixel
  detection threshold (40) was too loose and let the rendered ground-plane
  color (color-difference-from-background ≈55) pollute the averaged color
  used for classification — raising the threshold to 90 (which still
  catches all three object palette colors, diff ≥175) fixed both. Second,
  after that fix, two *new* failures appeared: `test_ambiguous_frame_
  logged_not_crashed` failed because the ambiguous-frame's faded object was
  drawn outside the pixel region the Tier-1 filter and VLM actually sample
  from (a rendering-coordinates bug, fixed by moving the ellipse inside the
  sampled crop box), and `test_verification_pass_can_flip_outcome` failed
  *again*, for an unrelated reason: the verification pass correctly flipped
  the VLM's object-type classification but `alert_agent.py` only copied the
  revised `confidence` and `caption` back onto the detection, not the
  `object_type` itself — so the rule checks downstream still saw the
  original, wrong classification. Fixed by adding an explicit
  `_object_type_from_caption()` step and writing it back alongside the
  other two fields. A third, smaller defect was caught in a final
  pre-submission review rather than by any test: `check_after_hours()`
  only ever received the hour as an integer and had hardcoded a literal
  `":xx"` placeholder in place of the real minute in the alert reasoning
  text shown to the user — already baked into a rendered demo-video slide
  before anyone looked twice. Fixed by threading the real minute through
  and regenerating the affected slide, which is itself the behavior a
  final review is for: catching what passing tests don't assert on.
- **Documentation and this report:** drafted collaboratively, but every
  design rationale, trade-off, and number in this report reflects a
  decision actually made and justified during the build, not a template.
- **Demo video generation:** the submission video itself was generated by a
  script (`demo/make_video.py`) that runs the real pipeline, renders a
  slide per step from its actual output, synthesizes narration via gTTS,
  and stitches the result with ffmpeg — built collaboratively with Claude
  as a time-saving automation, not a replacement for understanding the
  system being demonstrated.

## 7. What I'd improve with more time

1. **Validate against real or stock drone footage**, not synthetic
   PIL-rendered scenes. Moondream2 now genuinely loads and runs (Section
   5), and its real numbers against synthetic frames (40% caption
   accuracy, 0% recall) show exactly why: a photo-trained VLM needs
   photographic input to do what it's actually good at. Real footage is
   the honest next step, not more synthetic scenarios.
2. **Run the live LLM-agent path (`src/llm_agent.py`) against a real
   model.** The tool-calling loop is implemented on LangChain's current
   `create_agent` API and genuinely tested against a scripted fake model
   (`tests/test_llm_agent.py`), but no `OPENAI_API_KEY`/`ANTHROPIC_API_KEY`
   was available in this build environment to exercise it against a real
   model's actual judgment. (A reviewer with their own key can run it
   as-is — see README, "to run it live.")
3. **Extend the live LLM agent to genuinely open-ended reasoning** — e.g.
   "is this *sequence* of individually-unremarkable events, taken
   together, suspicious" — once it's been validated against a real model
   (point 2), since that's exactly the kind of judgment the current fixed
   rules can't make and a live agent, now that it exists, actually could.
4. **Re-run `eval/run_eval.py --real` once real footage exists**, to get
   Moondream2 accuracy/latency numbers that reflect its actual operating
   domain rather than this project's placeholder renders.
5. **Scale seams named but not built** (full detail in `docs/scaling.md`):
   Postgres in place of SQLite, a sharded/managed vector store in place of
   a single local Chroma instance, and a message queue (Kafka/Redis
   Streams) between frame ingestion and the detection pipeline for a real
   multi-drone, multi-site deployment.
