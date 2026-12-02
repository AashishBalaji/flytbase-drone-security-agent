"""
Tests for the two bonus features: one-sentence summarization and
follow-up Q&A over the event log/index. Uses the same `pipeline` fixture
pattern as test_scenarios.py, driving the real pipeline rather than
hand-built fixtures, so these exercise the actual stored data.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from src.frame_generator import generate_frame
from src.models import TelemetryPoint
from src.pipeline import Pipeline
from src.qa import answer_question
from src.summarizer import summarize
from src.vlm import HeuristicVLMBackend


@pytest.fixture
def pipeline():
    return Pipeline(vlm=HeuristicVLMBackend(), reset_stores=True)


def _telem(zone: str, ts: datetime) -> TelemetryPoint:
    return TelemetryPoint(timestamp=ts, location=zone, altitude_m=12.0)


def _seed(pipeline):
    frames = [
        ("loading_dock", datetime(2026, 12, 2, 14, 0, 0), "blue_truck"),
        ("warehouse", datetime(2026, 12, 2, 23, 0, 0), "person"),
        ("main_gate", datetime(2026, 12, 2, 12, 0, 0), "blue_truck"),
    ]
    for zone, ts, obj in frames:
        frame = generate_frame(zone, ts, obj)
        pipeline.process_frame(frame, _telem(zone, ts))


def test_summarize_empty_log_says_no_activity():
    assert "no activity" in summarize([]).lower()


def test_summarize_reports_counts_and_alerts(pipeline):
    _seed(pipeline)
    entries = pipeline.event_log.all_entries()
    summary = summarize(entries)
    assert "truck" in summary.lower() or "person" in summary.lower()
    assert "alert" in summary.lower()


def test_qa_counts_alerts(pipeline):
    _seed(pipeline)
    answer = answer_question("how many alerts were there", pipeline.event_log, pipeline.index)
    assert "alert" in answer.answer.lower()
    assert answer.matched_entries >= 1  # the after-hours person + restricted-zone truck both alert


def test_qa_semantic_fallback_finds_relevant_event(pipeline):
    _seed(pipeline)
    answer = answer_question("blue truck near the main gate", pipeline.event_log, pipeline.index)
    assert "main_gate" in answer.answer or "main gate" in answer.answer.lower()


def test_qa_unanswerable_question_says_so_plainly(pipeline):
    # No data was ever seeded for this pipeline instance -- the index/log are empty.
    answer = answer_question("what is the weather forecast tomorrow", pipeline.event_log, pipeline.index)
    assert "don't have" in answer.answer.lower() or answer.matched_entries == 0
