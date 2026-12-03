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

st.set_page_config(page_title="Drone Security Analyst Agent", layout="wide", page_icon="🛰")

# ---------------------------------------------------------------------------
# Theme -- matches the dark palette used in the architecture diagram and the
# demo video, so the report / video / diagram / dashboard all read as one
# consistent submission rather than four unrelated artifacts.
# ---------------------------------------------------------------------------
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
    '<div class="brand-bar"><div class="dot"></div>'
    '<span class="brand-label">FlytBase &middot; Agentic AI Engineer Assign
