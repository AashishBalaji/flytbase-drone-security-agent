# Scaling seams

This prototype is deliberately sized for one drone, one operator, a local
machine, and a 20-hour build window. The design choices in `docs/ADRs.md`
each name a specific simplification made to hit that scope honestly rather
than build unused infrastructure. This doc names where those seams are and
what replaces each piece at real fleet scale — not built here, but designed
so the swap is localized rather than a rewrite.

| Today (this prototype) | At scale (multi-drone, multi-site) | Why the seam is already there |
|---|---|---|
| SQLite (`event_log.py`), single file | Postgres (or similar), one logical database | `EventLog`'s public methods (`insert`, `all_entries`, `by_object_type`, `after`, `alerts`) are the only surface the rest of the pipeline touches — swapping the implementation behind them doesn't touch `pipeline.py` or `alert_agent.py`. |
| Single local Chroma `PersistentClient` | Sharded or managed vector store (e.g. a hosted Chroma cluster, pgvector, or a managed vector DB) | `FrameIndex.add`/`query` are the only entry points; multi-drone data would shard by drone/site ID at the collection level without changing the query interface callers use. |
| Direct in-process function calls (`pipeline.process_frame` called synchronously per frame) | A message queue (Kafka or Redis Streams) between frame ingestion and the detection/alerting pipeline | Each drone becomes a producer; the pipeline becomes a consumer group, which also naturally gives horizontal scaling (more consumers under load) and replay (re-run a time window through a fixed model version for regression testing). |
| One `StateTracker` instance, one `BaselineTracker` instance, in-process dicts | Keyed by drone/site ID, backed by a shared store (Redis) instead of an in-process dict | The current keys are already `(zone, object_type)` and `(zone, hour)` — scoping by drone/site is an additive key, not a redesign. |
| Rule checks and the dwell-counter (`rules.py`, `state_tracker.py`) | A CEP engine or stream-processing framework for cross-drone/cross-site temporal correlation (e.g. "the same vehicle seen at two sites within an hour") | Named explicitly in ADR-003 — today's rules are a fixed, small set; cross-entity correlation across a fleet is a different class of problem the current design doesn't try to solve. |
| Chroma indexing caption *text* (ADR-005) | CLIP-style image embeddings alongside or instead of text embeddings | Would add a second `add()` call with an image embedding model; the query interface (`FrameIndex.query`) doesn't need to change shape, just gain an image-similarity mode. |
| Deterministic rule-based agent decision (ADR-006) | Live LLM-driven `AgentExecutor` for genuinely open-ended reasoning (e.g. "is this sequence of events, taken together, suspicious in a way no single rule catches") | The tool surface (verification-pass tool, rule checks) and the reasoning-trace contract are already LLM-agent-shaped; what's missing is the LLM loop itself, which is an additive wire-up, not a redesign of the contract. |

The common thread: every "today" column entry is reachable only through a
narrow, already-defined interface (a class's public methods, not its
internals). That's what makes each row a seam instead of a rewrite.
