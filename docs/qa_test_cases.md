# QA Test Cases

17 automated test cases, all passing, run via `python -m pytest tests/ -v`.
Each one below maps directly to a test function in `tests/test_scenarios.py`
or `tests/test_bonus_features.py` — this document is the human-readable
version of what those tests actually check, not a separate claim.

## Core pipeline scenarios (`tests/test_scenarios.py`)

| ID | Scenario | Steps | Expected result | Status |
|---|---|---|---|---|
| TC-01 | Ordinary object at a restricted zone | A blue truck frame at `main_gate`, 12:00 | Logged as `blue_truck`; alert fires with `restricted_zone_entry` (main_gate is restricted regardless of hour) | ✅ Pass |
| TC-02 | Loitering after hours | A person frame at `warehouse` repeated at 0, 1, and 3 minutes past midnight | An alert fires (`loitering` or `after_hours_presence`); alert carries a non-empty reasoning trace | ✅ Pass |
| TC-03 | Repeat visit, not duplicated | Same truck at `loading_dock` at 10:00, then again at 14:00 | Console log shows "visit #2" — the second visit is recognized as a new visit, not silently merged or duplicated | ✅ Pass |
| TC-04 | Query returns matching events | Log a truck at `loading_dock`, then query "truck events" | At least one match returned, and at least one match's caption actually mentions "truck" | ✅ Pass |
| TC-05 | Semantic query sanity check | Log a person at `warehouse` at 00:30, then query "person loitering at night near warehouse" | At least one match returned (semantic match, not exact keyword match) | ✅ Pass |
| TC-06 | Restricted zone fires regardless of time | A person frame at `server_room` at 14:00 (business hours, not after-hours) | Alert still fires with `restricted_zone_entry` — confirms the rule is independent of the after-hours rule | ✅ Pass |
| TC-07 | Ambiguous frame does not crash the pipeline | A deliberately low-contrast/ambiguous frame | Pipeline returns a detection object without raising an exception or silently dropping the frame | ✅ Pass |
| TC-08 | Out-of-order telemetry doesn't corrupt state | Process a person frame at 05:00, then an "earlier" person frame timestamped 04:00 (arrives late/out of order) | Dwell-time calculation never goes negative | ✅ Pass |
| TC-09 | Concurrent objects, same zone, no state collision | A person and a truck both appear in `warehouse` at the same timestamp | Each object type's visit count is tracked independently (1 and 1, not merged or overwritten) | ✅ Pass |
| TC-10 | **Verification pass flips the outcome** | Hand-build a low-confidence (`0.2`), unclassified detection; request verification with ground-truth hint `"person"` | Verification pass fires, `outcome_changed=True`, object type revises to `person`, and — critically — an alert actually fires off the *revised* classification | ✅ Pass |
| TC-11 | Verification pass is not triggered without cause | A low-confidence (`0.3`), "none"-type detection, no verification hint given | No verification attempted, no alert — confirms the system doesn't verify indiscriminately, only when there's a real reason to re-check | ✅ Pass |
| TC-12 | Adaptive baseline flags, then learns from correction | Record loading-dock counts of 2, 3, then a spike of 9 at hour 10 | First reading: flagged anomalous. After `apply_correction`, the *same* count of 9 replayed: no longer anomalous | ✅ Pass |

## Bonus feature scenarios (`tests/test_bonus_features.py`)

| ID | Scenario | Steps | Expected result | Status |
|---|---|---|---|---|
| TC-13 | Summarize an empty log | Call `summarize([])` | Returns a plain "no activity observed" sentence, not an error | ✅ Pass |
| TC-14 | Summarize a populated log | Seed a truck delivery, an after-hours person, and a restricted-zone truck; summarize all entries | One sentence mentioning the observed object type(s) and alert count | ✅ Pass |
| TC-15 | Q&A: alert counting | Ask "how many alerts were there" against the seeded log | Answer states an alert count ≥ 1, matching the actual alerts logged | ✅ Pass |
| TC-16 | Q&A: semantic fallback | Ask "blue truck near the main gate" against the seeded log | Falls back to the semantic index and returns the matching main-gate event | ✅ Pass |
| TC-17 | Q&A: honest "I don't know" | Ask "what is the weather forecast tomorrow" against an empty log | Answer plainly states the system doesn't have data to answer this, rather than fabricating one | ✅ Pass |

## Deliberately NOT covered by this suite (and why)

- **Real Moondream2 VLM accuracy** — not run in CI (would require a model
  download and currently fails to load in this environment; see ADR-002
  and the report's §5). Quality is instead measured against the
  deterministic heuristic backend via `eval/run_eval.py`, which both
  backends share the same test harness for.
- **Concurrency / multi-drone races** — this prototype is single-drone,
  single-process; `docs/scaling.md` names what would need testing at
  that scale (message-queue ordering, cross-drone state isolation under
  load), not simulated here.
- **Load/throughput testing** — `eval/run_eval.py` reports per-frame
  latency on a small labeled set, not sustained throughput under a real
  video feed's frame rate.

## How to run this yourself

```bash
python3 -m pytest tests/ -v          # all 17 cases, verbose
python3 -m pytest tests/ -q          # all 17 cases, quiet summary
python3 -m pytest tests/test_scenarios.py::test_verification_pass_can_flip_outcome -v
                                      # a single case, e.g. TC-10
```
