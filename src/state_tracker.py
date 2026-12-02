"""
Dwell-time / state tracker.

Locked design decision (ADR-003): this replaces a formal Complex Event
Processing engine. CEP is the textbook-correct answer for temporal pattern
detection ("object present in zone for > N minutes"), but a full CEP engine
is out of scope for a 2-day build. A dict of counters implements the same
temporal-pattern idea at the right size for this problem -- that trade-off
is stated explicitly here and in the README, not silently taken.
"""
from __future__ import annotations

from datetime import timedelta

from src.models import DetectionEvent


class StateTracker:
    def __init__(self) -> None:
        # key: (zone, object_type) -> (first_seen, last_seen, visit_count_today)
        self._state: dict[tuple[str, str], dict] = {}

    def observe(self, detection: DetectionEvent) -> dict:
        """Update and return the dwell state for this (zone, object).

        Handles out-of-order / duplicate timestamps defensively (test case
        #11 in the plan): a timestamp earlier than what's already recorded
        as `last_seen` never moves `last_seen` backwards, and dwell time is
        never allowed to go negative.
        """
        key = (detection.zone, detection.object_type)
        entry = self._state.get(key)

        if entry is None:
            entry = {
                "first_seen": detection.timestamp,
                "last_seen": detection.timestamp,
                "visit_count_today": 1,
            }
            self._state[key] = entry
            return self._snapshot(entry)

        # Reject/ignore out-of-order timestamps rather than corrupting state.
        if detection.timestamp < entry["last_seen"]:
            return self._snapshot(entry)

        gap = detection.timestamp - entry["last_seen"]
        if gap > timedelta(minutes=10):
            # Treat as a new visit (object left and came back).
            entry["visit_count_today"] += 1
            entry["first_seen"] = detection.timestamp

        entry["last_seen"] = detection.timestamp
        self._state[key] = entry
        return self._snapshot(entry)

    @staticmethod
    def _snapshot(entry: dict) -> dict:
        dwell = entry["last_seen"] - entry["first_seen"]
        return {
            "first_seen": entry["first_seen"],
            "last_seen": entry["last_seen"],
            "dwell_seconds": max(0.0, dwell.total_seconds()),
            "visit_count_today": entry["visit_count_today"],
        }

    def dwell_seconds(self, zone: str, object_type: str) -> float:
        entry = self._state.get((zone, object_type))
        if entry is None:
            return 0.0
        return max(0.0, (entry["last_seen"] - entry["first_seen"]).total_seconds())

    def visit_count(self, zone: str, object_type: str) -> int:
        entry = self._state.get((zone, object_type))
        return entry["visit_count_today"] if entry else 0
