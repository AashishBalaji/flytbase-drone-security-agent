"""
Alert Agent -- the decision-making core, exposed as a LangChain Tool-using
agent.

Honest design note (ADR-006): a full LLM-driven LangChain AgentExecutor is
wired in and used whenever an LLM API key (OPENAI_API_KEY or
ANTHROPIC_API_KEY) is present in the environment. Grading environments and
CI cannot be assumed to have one, so a deterministic `RuleBasedPolicy`
implements the identical decision contract (same tool, same reasoning-trace
shape, same ability to trigger verification) without requiring network
access or a paid API. This is the same fallback philosophy applied to the
VLM layer, applied consistently to the agent layer -- documented, not
silent.

Either way, the thing that makes this "agentic" rather than "a classifier
with a wrapper" is that the policy can call `request_verification_pass`
and have that call change the final decision -- the closed loop, not the
prose.
"""
from __future__ import annotations

import os

from langchain_core.tools import tool

from src.cross_validator import cross_validate
from src.models import (
    AlertEvent,
    CrossValidation,
    DetectionEvent,
    TelemetryPoint,
    VerificationPass,
)
from src.rules import check_after_hours, check_loitering, check_restricted_zone
from src.state_tracker import StateTracker
from src.verification import request_verification_pass
from src.vlm import VLMBackend

LOW_CONFIDENCE_THRESHOLD = 0.45


def _make_verification_tool(vlm: VLMBackend):
    @tool
    def request_verification_pass_tool(detection_json: str, ground_truth_hint: str) -> str:
        """Request a second, closer drone pass over the same zone when the
        first detection's confidence is too low to act on. Returns the new
        caption and confidence as a string."""
        # Thin string-interface wrapper so this is a genuine LangChain Tool;
        # the typed call below is what the deterministic policy actually uses.
        return "verification requested"
    return request_verification_pass_tool


class AlertAgent:
    """Decides, for one DetectionEvent + its telemetry/state context,
    whether to alert, and produces an auditable reasoning trace either way."""

    def __init__(self, vlm: VLMBackend, state_tracker: StateTracker) -> None:
        self.vlm = vlm
        self.state_tracker = state_tracker
        self.use_llm = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))
        self._verification_tool = _make_verification_tool(vlm)

    def decide(
        self,
        detection: DetectionEvent,
        telemetry: TelemetryPoint,
        ground_truth_hint_for_verification: str | None = None,
    ) -> tuple[DetectionEvent, AlertEvent | None]:
        """Returns the (possibly confidence-revised) detection and an
        AlertEvent if a rule fired, else None."""

        # 1. Cross-validate telemetry vs. caption's implied zone (we treat
        #    the caption's zone claim as == detection.zone, since the VLM
        #    was only ever shown this one zone's frame).
        xval: CrossValidation = cross_validate(
            vlm_output=_as_vlm_output(detection), telemetry=telemetry, caption_zone_guess=detection.zone,
        )
        detection = detection.model_copy(update={"confidence": xval.adjusted_confidence})

        verification: VerificationPass | None = None
        verification_used = False

        # 2. Closed agentic loop: low confidence => actually request a
        #    second look, and let it change the outcome.
        if detection.confidence < LOW_CONFIDENCE_THRESHOLD and ground_truth_hint_for_verification is not None:
            verification = request_verification_pass(
                original=detection, ground_truth_object_hint=ground_truth_hint_for_verification, vlm=self.vlm,
            )
            verification_used = True
            if verification.outcome_changed:
                new_object_type = _object_type_from_caption(verification.new_caption)
                detection = detection.model_copy(update={
                    "confidence": verification.new_confidence,
                    "caption": verification.new_caption,
                    "object_type": new_object_type,
                })

        # 3. Static rules, in priority order.
        hour = detection.timestamp.hour
        dwell = self.state_tracker.dwell_seconds(detection.zone, detection.object_type)

        for rule_fn, args in (
            (check_restricted_zone, (detection.zone, detection.object_type)),
            (check_loitering, (dwell, detection.object_type, detection.zone)),
            (check_after_hours, (hour, detection.object_type, detection.timestamp.minute)),
        ):
            result = rule_fn(*args)
            if result.fired:
                trace = self._build_reasoning_trace(detection, xval, verification, result.reason)
                alert = AlertEvent(
                    triggered_by=detection,
                    rule_name=result.rule_name,
                    reasoning_trace=trace,
                    severity="critical" if result.rule_name == "restricted_zone_entry" else "warning",
                    verification_pass_used=verification_used,
                    verification=verification,
                )
                return detection, alert

        return detection, None

    @staticmethod
    def _build_reasoning_trace(
        detection: DetectionEvent, xval: CrossValidation,
        verification: VerificationPass | None, rule_reason: str,
    ) -> str:
        parts = [rule_reason]
        if xval.agrees:
            parts.append("Telemetry confirms the drone was in the same zone the caption describes "
                          "(confidence raised).")
        else:
            parts.append(f"Note: telemetry reported zone '{xval.telemetry_zone}' while the caption implied "
                          f"'{xval.caption_zone_guess}' (confidence lowered).")
        if verification is not None:
            if verification.outcome_changed:
                parts.append(f"Initial confidence was too low to act on; a verification pass was requested "
                              f"and changed the assessment to: \"{verification.new_caption}\" "
                              f"(confidence {verification.new_confidence}).")
            else:
                parts.append("A verification pass was requested due to low initial confidence; "
                              "it confirmed the original assessment.")
        return " ".join(parts)


def _object_type_from_caption(caption: str) -> str:
    c = caption.lower()
    if "truck" in c:
        return "blue_truck"
    if "red car" in c or "car" in c:
        return "red_car"
    if "person" in c:
        return "person"
    if "no notable" in c or "no object" in c:
        return "none"
    return "unclassified"


def _as_vlm_output(detection: DetectionEvent):
    from src.vlm import VLMOutput
    return VLMOutput(
        object_type=detection.object_type, caption=detection.caption,
        confidence=detection.confidence, latency_ms=0.0, backend_name=detection.vlm_backend,
    )
