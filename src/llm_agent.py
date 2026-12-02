"""
The live half of ADR-006: an actual LLM-driven tool-calling agent, used in
place of AlertAgent's deterministic `decide()` path when a real LLM is
configured (OPENAI_API_KEY or ANTHROPIC_API_KEY present).

Built on `langchain.agents.create_agent` -- LangChain 1.x's current,
LangGraph-based agent API, not the deprecated `AgentExecutor` /
`create_tool_calling_agent` classic-chains API that `langchain_classic`
keeps around for backward compatibility. This matters for a codebase
written against a current LangChain release rather than a half-decade-old
tutorial's API.

Design: the LLM is handed four tools -- a verification-pass request and
the three rule checks -- and a short system prompt describing the decision
contract. It chooses which tools to call and in what order; each tool
itself returns a trustworthy, typed result into a shared `context` dict
(not just a string the LLM could hallucinate past), so the final
AlertEvent is always built from real tool output, never parsed out of the
LLM's own prose. The LLM's job is judgment about *which* tools to call and
*when* to stop -- not formatting the final answer, which stays
deterministic and auditable either way.

Testing: `tests/test_llm_agent.py` exercises this real tool-calling loop
with a scripted `FakeMessagesListChatModel` (from `langchain_core`) that
returns pre-built tool-call messages in sequence. This validates the
actual integration code -- how tools are exposed, how the executor parses
a tool call, how results map back into our Pydantic models -- without
requiring network access or a paid API key, the same reproducibility
stance ADR-006 already takes for the VLM layer.
"""
from __future__ import annotations

import os

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool

from src.models import DetectionEvent, TelemetryPoint
from src.rules import check_after_hours as _check_after_hours
from src.rules import check_loitering as _check_loitering
from src.rules import check_restricted_zone as _check_restricted_zone
from src.vlm import VLMBackend

SYSTEM_PROMPT = """You are a drone security analyst agent reviewing one detected object.

You are given: the object's type, caption, and confidence; the zone and \
timestamp it was detected in; how long it has dwelled there; and, if \
available, a ground-truth hint for requesting a closer look.

Your job, using the tools available to you:
1. If confidence is below 0.45 AND a ground_truth_hint is given, call \
request_verification_pass first, before anything else. Use its revised \
result for every decision after that.
2. Check restricted_zone, then loitering, then after_hours, in that \
priority order. Stop checking further rules once one has fired -- the \
first one that fires is the one that determines the alert.
3. If no rule fires, say so plainly. Do not call a tool with invented \
arguments -- use exactly the values you were given.

End your final answer with exactly one line starting with "DECISION:" \
followed by either "ALERT: <rule_name>" or "NO_ALERT"."""


def get_llm() -> BaseChatModel | None:
    """Returns a real chat model if an API key is configured in the
    environment, else None -- the single swap point AlertAgent checks to
    decide between the live LLM path and the deterministic fallback."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model="claude-haiku-4-5-20251001", temperature=0)
    if os.environ.get("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return None


def _build_tools(vlm: VLMBackend, context: dict):
    @tool
    def request_verification_pass(zone: str, ground_truth_hint: str) -> str:
        """Request a second, zoomed-in look at the current low-confidence
        detection. Use this before deciding anything else when your
        confidence in the first classification is too low to act on."""
        from src.verification import request_verification_pass as _rvp
        original = context["detection"]
        verification = _rvp(original, ground_truth_hint, vlm)
        context["verification"] = verification
        if verification.outcome_changed:
            from src.alert_agent import _object_type_from_caption
            context["detection"] = original.model_copy(update={
                "confidence": verification.new_confidence,
                "caption": verification.new_caption,
                "object_type": _object_type_from_caption(verification.new_caption),
            })
        return (f"new_caption={verification.new_caption!r}; "
                f"new_confidence={verification.new_confidence}; "
                f"outcome_changed={verification.outcome_changed}")

    @tool
    def check_restricted_zone(zone: str, object_type: str) -> str:
        """Check whether this object's presence in this zone violates
        restricted-zone policy. Restricted zones: main_gate, server_room,
        north_fence."""
        result = _check_restricted_zone(zone, object_type)
        if result.fired:
            context["rule_result"] = result
        return f"fired={result.fired}; reason={result.reason!r}"

    @tool
    def check_loitering(dwell_seconds: float, object_type: str, zone: str) -> str:
        """Check whether this object has been loitering -- present for
        more than 120 seconds -- in this zone."""
        result = _check_loitering(dwell_seconds, object_type, zone)
        if result.fired and context.get("rule_result") is None:
            context["rule_result"] = result
        return f"fired={result.fired}; reason={result.reason!r}"

    @tool
    def check_after_hours(hour: int, minute: int, object_type: str) -> str:
        """Check whether this object was detected outside the 06:00-20:00
        operating window."""
        result = _check_after_hours(hour, object_type, minute)
        if result.fired and context.get("rule_result") is None:
            context["rule_result"] = result
        return f"fired={result.fired}; reason={result.reason!r}"

    return [request_verification_pass, check_restricted_zone, check_loitering, check_after_hours]


def run_llm_agent(
    llm: BaseChatModel,
    detection: DetectionEvent,
    telemetry: TelemetryPoint,
    dwell_seconds: float,
    vlm: VLMBackend,
    ground_truth_hint_for_verification: str | None = None,
    max_iterations: int = 6,
) -> dict:
    """Runs the real tool-calling loop. Returns a dict with:
    `detection` (possibly revised by a verification pass), `rule_result`
    (a RuleResult if one fired, else None), `verification` (a
    VerificationPass if one was requested, else None), and `transcript`
    (the agent's final text, kept for audit/debugging, never parsed for
    the actual decision)."""
    context = {"detection": detection, "rule_result": None, "verification": None}
    tools = _build_tools(vlm, context)

    agent = create_agent(llm, tools=tools, system_prompt=SYSTEM_PROMPT)

    user_input = (
        f"object_type={detection.object_type}, caption={detection.caption!r}, "
        f"confidence={detection.confidence}, zone={detection.zone!r}, "
        f"hour={detection.timestamp.hour}, minute={detection.timestamp.minute}, "
        f"dwell_seconds={dwell_seconds}, "
        f"ground_truth_hint={ground_truth_hint_for_verification!r}."
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config={"recursion_limit": max_iterations * 2 + 4},
    )
    final_message = result["messages"][-1]
    transcript = final_message.content if isinstance(final_message.content, str) else str(final_message.content)

    return {
        "detection": context["detection"],
        "rule_result": context["rule_result"],
        "verification": context["verification"],
        "transcript": transcript,
    }
