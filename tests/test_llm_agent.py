"""
Tests for the live LLM-driven tool-calling agent (src/llm_agent.py), the
other half of ADR-006. These run without any API key or network access by
using a scripted fake chat model that returns pre-built tool-call messages
in a fixed sequence -- the same reproducibility stance the rest of this
build takes with the VLM layer (HeuristicVLMBackend) and the deterministic
agent path. What's actually being validated here is the *integration
code*: that tools are exposed correctly, that LangChain's tool-calling
loop (via `langchain.agents.create_agent`) correctly invokes them, and
that the real typed results (RuleResult, VerificationPass) end up in the
`context` dict `run_llm_agent` returns -- not whether a real LLM "reasons
well", which depends on a model this environment doesn't have a key for.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolCall

from src.alert_agent import AlertAgent
from src.llm_agent import run_llm_agent
from src.models import DetectionEvent, TelemetryPoint
from src.state_tracker import StateTracker
from src.vlm import HeuristicVLMBackend


class ScriptedFakeChatModel(FakeMessagesListChatModel):
    """A FakeMessagesListChatModel that also supports `bind_tools` (by
    returning itself unchanged) -- the base fake model in langchain_core
    doesn't implement bind_tools, which `create_agent` requires. The
    model's responses are pre-scripted either way, so binding tool
    schemas to it has no effect on what it returns; it's needed purely
    to satisfy the agent graph's setup, not to influence behavior."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def _telem(zone: str, ts: datetime) -> TelemetryPoint:
    return TelemetryPoint(timestamp=ts, location=zone, altitude_m=12.0)


def test_llm_agent_calls_restricted_zone_tool_and_fires_alert():
    """Scripts the fake LLM to call check_restricted_zone, see it fire,
    and stop -- validates the tool-calling loop end to end against a
    real restricted-zone detection."""
    ts = datetime(2026, 12, 2, 12, 0, 0)
    detection = DetectionEvent(
        frame_id="f1", timestamp=ts, zone="main_gate", object_type="blue_truck",
        caption="A blue truck is visible at main_gate.", confidence=0.9,
        vlm_backend="heuristic-pixel-v1",
    )
    tc = ToolCall(name="check_restricted_zone", args={"zone": "main_gate", "object_type": "blue_truck"}, id="c1")
    msg1 = AIMessage(content="", tool_calls=[tc])
    msg2 = AIMessage(content="The truck is in a restricted zone. DECISION: ALERT: restricted_zone_entry")
    fake_llm = ScriptedFakeChatModel(responses=[msg1, msg2])

    result = run_llm_agent(
        llm=fake_llm, detection=detection, telemetry=_telem("main_gate", ts),
        dwell_seconds=5.0, vlm=HeuristicVLMBackend(), ground_truth_hint_for_verification=None,
    )

    assert result["rule_result"] is not None
    assert result["rule_result"].fired is True
    assert result["rule_result"].rule_name == "restricted_zone_entry"
    assert "ALERT" in result["transcript"]


def test_llm_agent_requests_verification_and_revises_detection():
    """Scripts the fake LLM to call request_verification_pass first (the
    required behavior for a low-confidence detection with a hint), then
    check_restricted_zone -- validates that a verification pass triggered
    by the LLM actually revises the shared detection object, the same
    closed loop the deterministic path is tested for."""
    ts = datetime(2026, 12, 2, 22, 30, 0)
    detection = DetectionEvent(
        frame_id="f2", timestamp=ts, zone="server_room", object_type="unclassified",
        caption="An indistinct object is present.", confidence=0.2,
        vlm_backend="heuristic-pixel-v1",
    )
    tc1 = ToolCall(name="request_verification_pass", args={"zone": "server_room", "ground_truth_hint": "person"}, id="c1")
    tc2 = ToolCall(name="check_restricted_zone", args={"zone": "server_room", "object_type": "person"}, id="c2")
    msg1 = AIMessage(content="", tool_calls=[tc1])
    msg2 = AIMessage(content="", tool_calls=[tc2])
    msg3 = AIMessage(content="Confidence is now high enough. DECISION: ALERT: restricted_zone_entry")
    fake_llm = ScriptedFakeChatModel(responses=[msg1, msg2, msg3])

    result = run_llm_agent(
        llm=fake_llm, detection=detection, telemetry=_telem("server_room", ts),
        dwell_seconds=0.0, vlm=HeuristicVLMBackend(), ground_truth_hint_for_verification="person",
    )

    assert result["verification"] is not None
    assert result["verification"].outcome_changed is True
    assert result["detection"].object_type == "person"  # revised by the verification pass
    assert result["rule_result"].fired is True


def test_llm_agent_no_rule_fires_returns_no_alert():
    """Scripts the fake LLM to check a rule that doesn't fire and
    conclude NO_ALERT -- confirms a quiet scene genuinely produces no
    rule_result, not an accidental alert."""
    ts = datetime(2026, 12, 2, 14, 0, 0)
    detection = DetectionEvent(
        frame_id="f3", timestamp=ts, zone="loading_dock", object_type="blue_truck",
        caption="A blue truck is visible at loading_dock.", confidence=0.9,
        vlm_backend="heuristic-pixel-v1",
    )
    tc = ToolCall(name="check_restricted_zone", args={"zone": "loading_dock", "object_type": "blue_truck"}, id="c1")
    msg1 = AIMessage(content="", tool_calls=[tc])
    msg2 = AIMessage(content="Not a restricted zone, ordinary delivery. DECISION: NO_ALERT")
    fake_llm = ScriptedFakeChatModel(responses=[msg1, msg2])

    result = run_llm_agent(
        llm=fake_llm, detection=detection, telemetry=_telem("loading_dock", ts),
        dwell_seconds=5.0, vlm=HeuristicVLMBackend(), ground_truth_hint_for_verification=None,
    )

    assert result["rule_result"] is None
    assert "NO_ALERT" in result["transcript"]


def test_alert_agent_uses_llm_path_when_llm_is_injected():
    """Integration check one level up: AlertAgent._decide_with_llm wires
    the live agent's structured result into a real AlertEvent with the
    same shape as the deterministic path -- this is the seam the two
    paths share, exercised with AlertAgent itself rather than calling
    run_llm_agent directly."""
    ts = datetime(2026, 12, 2, 12, 0, 0)
    detection = DetectionEvent(
        frame_id="f4", timestamp=ts, zone="main_gate", object_type="blue_truck",
        caption="A blue truck is visible at main_gate.", confidence=0.9,
        vlm_backend="heuristic-pixel-v1",
    )
    tc = ToolCall(name="check_restricted_zone", args={"zone": "main_gate", "object_type": "blue_truck"}, id="c1")
    msg1 = AIMessage(content="", tool_calls=[tc])
    msg2 = AIMessage(content="DECISION: ALERT: restricted_zone_entry")
    fake_llm = ScriptedFakeChatModel(responses=[msg1, msg2])

    agent = AlertAgent(vlm=HeuristicVLMBackend(), state_tracker=StateTracker())
    agent.llm = fake_llm  # inject the fake in place of get_llm()'s real-provider result

    revised, alert = agent.decide(detection, _telem("main_gate", ts))

    assert alert is not None
    assert alert.rule_name == "restricted_zone_entry"
    assert alert.severity == "critical"
    assert "live LLM agent" in alert.reasoning_trace
