"""
Telemetry <-> caption cross-validator.

This is the concrete implementation of "agent uses context across
modalities" rather than treating video and telemetry as two streams that
never actually talk to each other. If the VLM's caption and the drone's
own GPS/zone telemetry disagree about where something is happening,
that disagreement is itself a signal worth lowering confidence over;
agreement raises it. Cheap (a few lines), but it's a direct, working
instance of the multimodal-fusion idea, not just a paragraph about it.
"""
from __future__ import annotations

from src.models import CrossValidation, TelemetryPoint
from src.vlm import VLMOutput

AGREE_BOOST = 0.12
DISAGREE_PENALTY = 0.25


def cross_validate(vlm_output: VLMOutput, telemetry: TelemetryPoint, caption_zone_guess: str) -> CrossValidation:
    agrees = caption_zone_guess == telemetry.location
    base = vlm_output.confidence
    adjusted = min(1.0, base + AGREE_BOOST) if agrees else max(0.0, base - DISAGREE_PENALTY)
    return CrossValidation(
        telemetry_zone=telemetry.location,
        caption_zone_guess=caption_zone_guess,
        agrees=agrees,
        adjusted_confidence=round(adjusted, 2),
    )
