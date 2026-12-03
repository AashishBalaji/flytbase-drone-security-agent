"""
Drone Security Analyst Agent -- live dashboard.

This is the "deployed link" deliverable: it runs the REAL pipeline
(src/pipeline.py, src/alert_agent.py, src/cross_validator.py, etc. -- the
exact same code the test suite and eval harness exercise) against the
scripted demo scenario (demo/scenario_script.py) on first load, then reads
the resulting event log + semantic frame index live. Nothing displayed here
is hand-typed or faked for the screenshot.

It intentionally runs with HeuristicVLMBackend rather than the real
Moondream2 model: Moondream2 is verified separately (see docs/ADRs.md
ADR-002 and the eval numbers in the report) but is far too heavy (a
multi-GB CPU model load) for a free-tier hosting box to run reliably on
every visitor's first page load. The heuristic backend is the same
deterministic, always-available fallback the production pipeline itself
falls back to if the real VLM can't load (ADR-002) -- so this dashboard is
showing a real, documented code path, not a stand-in invented for the demo.
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.event_log import EventLog
from src.indexer import FrameIndex
from src.qa import answer_question

st.set_page_config(page_title="Drone Security Analyst Agent", layout="wide", page_icon="🛰️")


@st.cache_resource(show_spinner="Running the real pipeline against the demo scenario...")
def seed_and_load():
    import demo.scenario_script as scenario

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        scenario.main()
    return EventLog(), FrameIndex(), buf.getvalue()


event_log, index, scenario_log = seed_and_load()

st.title("🛰️ Drone Security Analyst Agent")
st.caption(
    "FlytBase take-home assignment — tiered perception (Tier-1 pixel-diff filter → VLM), "
    "telemetry cross-validation, an agentic verification pass, an adaptive baseline that "
    "learns from human correction, and a queryable event log. This page runs the real "
    "pipeline live on load; nothing below is mocked."
)

entries = event_log.all_entries()
alerts = event_log.alerts()
verifications_used = sum(
    1 for e in entries if e.reasoning_trace and "verification" in e.reasoning_trace.lower()
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Frames processed", len(entries))
c2.metric("Alerts raised", len(alerts))
c3.metric("Zones observed", len({e.zone for e in entries}))
c4.metric("Verification passes used", verifications_used)

tab_logs, tab_alerts, tab_query, tab_qa, tab_trace = st.tabs(
    ["📋 Event Log", "🚨 Alerts", "🔎 Query Frames", "💬 Ask a Question", "🧠 Scenario Walkthrough"]
)

with tab_logs:
    st.subheader("All logged frames, newest first")
    for e in sorted(entries, key=lambda x: x.timestamp, reverse=True):
        icon = "🚨" if e.is_alert else "✅"
        st.markdown(
            f"{icon} **[{e.timestamp}]** `{e.zone}` — {e.caption}  \n"
            f"<span style='color:#888;font-size:0.85em'>object: {e.object_type} · "
            f"confidence: {e.confidence:.2f}</span>",
            unsafe_allow_html=True,
        )
        st.divider()

with tab_alerts:
    st.subheader("Alerts")
    if not alerts:
        st.info("No alerts were raised in this scenario run.")
    for a in alerts:
        severity = (a.severity or "").upper()
        st.error(f"**[{a.timestamp}]** `{a.zone}` — {a.caption}  \n**{severity}** · rule: `{a.rule_name}`")
        if a.reasoning_trace:
            with st.expander("Reasoning trace"):
                st.write(a.reasoning_trace)

with tab_query:
    st.subheader("Semantic query over the indexed event log")
    st.caption("Try: \"show all truck events\" or \"loitering near the main gate\"")
    q = st.text_input("Query", "", key="query_box")
    if q:
        result = index.query(q)
        st.caption(f"{len(result.matches)} match(es) in {result.latency_ms:.1f}ms")
        for m in result.matches:
            st.markdown(f"**[{m.timestamp}]** `{m.zone}` — {m.caption}")

with tab_qa:
    st.subheader("Follow-up questions (bonus feature)")
    st.caption("Answers are computed from the actual logged data (src/qa.py), not an LLM guess.")
    q2 = st.text_input("Ask about what happened", "How many alerts were there?", key="qa_box")
    if st.button("Ask") and q2:
        ans = answer_question(q2, event_log, index)
        st.success(ans.answer)

with tab_trace:
    st.subheader("Scripted demo scenario that seeded this dashboard")
    st.caption("This is the exact script output from demo/scenario_script.py, driving the real pipeline.")
    st.code(scenario_log, language="text")

st.divider()
st.caption(
    "Source: github.com/AashishBalaji/flytbase-drone-security-agent — "
    "the Moondream2 VLM backend is verified separately in the report and demo video; "
    "this live dashboard runs the lightweight deterministic backend for reliable hosting."
)
