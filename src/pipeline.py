"""
End-to-end pipeline orchestrator. This is what both the test suite and the
eval harness drive, and what the demo script runs for the video.
"""
from __future__ import annotations

from src.alert_agent import AlertAgent
from src.baseline_tracker import BaselineTracker
from src.event_log import EventLog
from src.indexer import FrameIndex
from src.models import DetectionEvent, LogEntry, SimulatedFrame, TelemetryPoint
from src.state_tracker import StateTracker
from src.tier1_filter import is_worth_analyzing
from src.vlm import VLMBackend


class Pipeline:
    def __init__(self, vlm: VLMBackend, reset_stores: bool = False) -> None:
        self.vlm = vlm
        self.state_tracker = StateTracker()
        self.baseline_tracker = BaselineTracker()
        self.event_log = EventLog(reset=reset_stores)
        self.index = FrameIndex(reset=reset_stores)
        self.agent = AlertAgent(vlm=vlm, state_tracker=self.state_tracker)

    def process_frame(
        self,
        frame: SimulatedFrame,
        telemetry: TelemetryPoint,
        ambiguous_object_hint: str | None = None,
    ):
        """Process one frame end-to-end. Returns (detection, alert_or_None).

        `ambiguous_object_hint` is only used if the agent decides to request
        a verification pass -- it stands in for "the drone flew closer and
        looked at the same physical spot again."
        """
        if not is_worth_analyzing(frame):
            entry = LogEntry(
                frame_id=frame.frame_id, timestamp=frame.timestamp, zone=frame.zone,
                object_type="none", caption=f"No activity in {frame.zone}.",
                confidence=0.95, is_alert=False,
            )
            self.event_log.insert(entry)
            self.index.add(entry)
            return None, None

        vlm_out = self.vlm.describe(frame)
        detection = DetectionEvent(
            frame_id=frame.frame_id, timestamp=frame.timestamp, zone=frame.zone,
            object_type=vlm_out.object_type, caption=vlm_out.caption,
            confidence=vlm_out.confidence, vlm_backend=vlm_out.backend_name,
        )

        self.state_tracker.observe(detection)
        detection, alert = self.agent.decide(
            detection, telemetry, ground_truth_hint_for_verification=ambiguous_object_hint,
        )

        entry = LogEntry(
            frame_id=detection.frame_id, timestamp=detection.timestamp, zone=detection.zone,
            object_type=detection.object_type, caption=detection.caption,
            confidence=detection.confidence, is_alert=alert is not None,
            rule_name=alert.rule_name if alert else None,
            reasoning_trace=alert.reasoning_trace if alert else None,
            severity=alert.severity if alert else None,
        )
        self.event_log.insert(entry)
        self.index.add(entry)

        visit_count = self.state_tracker.visit_count(detection.zone, detection.object_type)
        if visit_count > 1:
            from src.rules import check_repeat_visit
            note = check_repeat_visit(visit_count, detection.object_type, detection.zone)
            if note:
                print(f"[log-only] {note}")

        return detection, alert

    def query(self, text: str):
        return self.index.query(text)
