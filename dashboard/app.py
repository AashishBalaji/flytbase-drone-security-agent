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

THEME = {
    "blue":   {"bg": "#1e2636", "accent": "#5a96f0", "sub": "#a3abc2"},
    "amber":  {"bg": "#2e2614", "accent": "#ebaa46", "sub": "#d8c398"},
    "green":  {"bg": "#163626", "accent": "#5ac88c", "sub": "#a6ddc0"},
    "red":    {"bg": "#341a1a", "accent": "#eb5a5a", "sub": "#eab3b3"},
    "purple": {"bg": "#2a1e3c", "accent": "#af78eb", "sub": "#cbb3eb"},
    "teal":   {"bg": "#163838", "accent": "#50cdcd", "sub": "#9bd9d9"},
}

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #0e111a 0%, #08090e 100%); }
    .block-container { padding-top: 2rem; max-width: 1150px; }
    h1, h2, h3 { color: #ebeef6 !important; }
    p, span, label, .stCaption, [data-testid="stCaptionContainer"] { color: #a3abc2 !important; }
    [data-testid="stMetric"] {
        background: #161b28; border: 1px solid #2a3245; border-radius: 12px;
        padding: 14px 18px 10px 18px;
    }
    [data-testid="stMetricLabel"] { color: #a3abc2 !important; }
    [data-testid="stMetricValue"] { color: #ebeef6 !important; }
    .stTabs [data-baseweb="tab"] { color: #a3abc2; font-weight: 600; }
    .stTabs [aria-selected="true"] { color: #5a96f0 !important; }
    .brand-bar {
        display: flex; align-items: center; gap: 10px; margin-bottom: 4px;
    }
    .brand-bar .dot { width: 14px; height: 14px; border-radius: 50%; border: 2px solid #5a96f0; }
    .brand-label {
        font-size: 12px; font-weight: 700; letter-spacing: 1.5px; color: #7d879c;
        text-transform: uppercase;
    }
    .event-card {
        border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;
        border-left: 4px solid; border: 1px solid rgba(255,255,255,0.06);
    }
    .event-meta { font-size: 0.8em; color: #8c93a4; margin-top: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Running the real pipeline against the demo scenario...")
def seed_and_load():
    import demo.scenario_script as scenario

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        scenario.main()
    return EventLog(), FrameIndex(), buf.getvalue()


event_log, index, scenario_log = seed_and_load()

st.markdown(
    """<div class="brand-bar"><div class="dot"></div><span class="brand-label">FlytBase &middot; Agentic AI Engineer Assignment</span></div>""",
    unsafe_allow_html=True,
)
st.title("🛰️ Drone Security Analyst Agent")
st.caption(
    "Tiered perception (Tier-1 pixel-diff filter → VLM), telemetry cross-validation, an "
    "agentic verification pass, an adaptive baseline that learns from human correction, and "
    "a queryable event log. This page runs the real pipeline live on load — nothing below is mocked."
)

entries = event_log.all_entries()
alerts = event_log.alerts()
verifications_used = sum(
    1 for e in entries if e.reasoning_trace and "verification" in e.reasoning_trace.lower()
)

st.write("")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Frames processed", len(entries))
c2.metric("Alerts raised", len(alerts))
c3.metric("Zones observed", len({e.zone for e in entries}))
c4.metric("Verification passes used", verifications_used)
st.write("")

tab_logs, tab_alerts, tab_query, tab_qa, tab_trace = st.tabs(
    ["📋 Event Log", "🚨 Alerts", "🔎 Query Frames", "💬 Ask a Question", "🧠 Scenario Walkthrough"]
)


def event_card(timestamp, zone, caption, object_type, confidence, theme_key, badge):
    t = THEME[theme_key]
    st.markdown(
        f"""
        <div class="event-card" style="background:{t['bg']}; border-left-color:{t['accent']};">
            <div style="display:flex; justify-content:space-between; align-items:baseline;">
                <span style="color:#ebeef6; font-weight:600;">{zone}</span>
                <span style="color:{t['accent']}; font-size:0.75em; font-weight:700; letter-spacing:0.5px;">
                    {badge}
                </span>
            </div>
            <div style="color:{t['sub']}; margin-top:2px;">{caption}</div>
            <div class="event-meta">[{timestamp}] · object: {object_type} · confidence: {confidence:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


with tab_logs:
    st.subheader("All logged frames, newest first")
    for e in sorted(entries, key=lambda x: x.timestamp, reverse=True):
        theme_key = "red" if e.is_alert else "green"
        badge = "ALERT" if e.is_alert else "LOGGED"
        event_card(e.timestamp, e.zone, e.caption, e.object_type, e.confidence, theme_key, badge)

with tab_alerts:
    st.subheader("Alerts")
    if not alerts:
        st.info("No alerts were raised in this scenario run.")
    for a in alerts:
        severity = (a.severity or "").upper()
        theme_key = "red" if severity == "CRITICAL" else "amber"
        event_card(a.timestamp, a.zone, a.caption, a.object_type, a.confidence, theme_key, severity or "ALERT")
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
            event_card(m.timestamp, m.zone, m.caption, m.object_type, m.confidence, "blue", "MATCH")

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
