"""Static alert rules (ADR-003 companion: the deterministic half of the
two-tier rules layer -- static rules + adaptive baseline from
baseline_tracker.py)."""
from __future__ import annotations

from dataclasses import dataclass

RESTRICTED_ZONES = {"main_gate", "server_room", "north_fence"}
AFTER_HOURS_START = 20  # 20:00
AFTER_HOURS_END = 6     # 06:00
LOITER_THRESHOLD_SECONDS = 120  # 2 minutes, per the locked plan


@dataclass
class RuleResult:
    fired: bool
    rule_name: str
    reason: str


def check_after_hours(hour: int, object_type: str, minute: int = 0) -> RuleResult:
    is_after_hours = hour >= AFTER_HOURS_START or hour < AFTER_HOURS_END
    if is_after_hours and object_type in {"person", "blue_truck", "red_car", "vehicle"}:
        return RuleResult(True, "after_hours_presence",
                           f"{object_type} detected at {hour:02d}:{minute:02d}, outside the 06:00-20:00 operating window.")
    return RuleResult(False, "after_hours_presence", "")


def check_loitering(dwell_seconds: float, object_type: str, zone: str) -> RuleResult:
    if dwell_seconds > LOITER_THRESHOLD_SECONDS and object_type in {"person", "blue_truck", "red_car", "vehicle"}:
        return RuleResult(True, "loitering",
                           f"{object_type} has remained in {zone} for {int(dwell_seconds)}s, "
                           f"exceeding the {LOITER_THRESHOLD_SECONDS}s loitering threshold.")
    return RuleResult(False, "loitering", "")


def check_restricted_zone(zone: str, object_type: str) -> RuleResult:
    if zone in RESTRICTED_ZONES and object_type in {"person", "blue_truck", "red_car", "vehicle"}:
        return RuleResult(True, "restricted_zone_entry",
                           f"{object_type} entered restricted zone '{zone}'.")
    return RuleResult(False, "restricted_zone_entry", "")


def check_repeat_visit(visit_count: int, object_type: str, zone: str) -> str | None:
    """Not an alert -- a log-only annotation, per the assignment's own
    'entered twice today' example."""
    if visit_count > 1 and object_type != "none":
        return f"{object_type} re-entered {zone} (visit #{visit_count} today)."
    return None
