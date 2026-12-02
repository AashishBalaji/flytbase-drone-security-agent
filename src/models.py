"""
Typed data contracts for the Drone Security Analyst Agent.

Every boundary between pipeline stages passes one of these models,
never a bare dict or string. This is deliberate: it is the cheapest
possible investment that eliminates an entire class of "worked in my
one demo run" bugs, and it is what lets the test suite assert on
structure instead of string-matching.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class TelemetryPoint(BaseModel):
    """A single simulated drone telemetry sample."""

    timestamp: datetime
    location: str  # zone name, e.g. "main_gate", "warehouse", "north_fence"
    altitude_m: float
    lat: float | None = None
    lon: float | None = None


class SimulatedFrame(BaseModel):
    """A synthetic video frame plus the ground truth used to render it.

    `ground_truth` is only ever used by the eval harness / tests to score
    the VLM's output against something known. The pipeline itself never
    reads `ground_truth` directly -- only `image_path`.
    """

    frame_id: str
    timestamp: datetime
    zone: str
    image_path: str
    ground_truth_object: str | None = None  # e.g. "person", "blue_truck", None for empty scene


class DetectionEvent(BaseModel):
    """Output of the VLM + Tier-1 filter for one frame."""

    frame_id: str
    timestamp: datetime
    zone: str
    object_type: str  # "person", "vehicle", "none", "unclassified"
    caption: str
    confidence: float = Field(ge=0.0, le=1.0)
    vlm_backend: str  # which backend produced this, for auditability


class CrossValidation(BaseModel):
    """Result of checking the VLM caption's implied zone against telemetry."""

    telemetry_zone: str
    caption_zone_guess: str
    agrees: bool
    adjusted_confidence: float = Field(ge=0.0, le=1.0)


class BaselineSignal(BaseModel):
    """Adaptive, learned-normality signal for a (zone, hour) bucket."""

    zone: str
    hour: int
    expected_count_range: tuple[int, int]
    observed_count: int
    is_anomalous: bool


class VerificationPass(BaseModel):
    """Record of a closed-loop re-check the agent requested on its own."""

    original_detection: DetectionEvent
    new_frame_id: str
    new_caption: str
    new_confidence: float
    outcome_changed: bool


class AlertEvent(BaseModel):
    """A finalized alert, with its reasoning exposed for audit."""

    triggered_by: DetectionEvent
    rule_name: str
    reasoning_trace: str
    severity: Literal["info", "warning", "critical"]
    verification_pass_used: bool = False
    verification: VerificationPass | None = None


class LogEntry(BaseModel):
    """What actually gets persisted to the event log, alert or not."""

    frame_id: str
    timestamp: datetime
    zone: str
    object_type: str
    caption: str
    confidence: float
    is_alert: bool
    rule_name: str | None = None
    reasoning_trace: str | None = None
    severity: str | None = None


class QueryResult(BaseModel):
    query: str
    matches: list[LogEntry]
    latency_ms: float
