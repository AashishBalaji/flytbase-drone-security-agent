"""
Adaptive baseline tracker (stretch feature, honestly scoped as such in the
plan -- the first thing cut under time pressure, implemented here in its
minimal form).

Static rules ("loitering = >2min", "after-hours = outside 06:00-20:00")
satisfy the assignment's literal "predefined rules" requirement. This
module answers a sharper question the rules alone can't: is this normal
*for this specific zone, at this specific hour*? Research surfaced during
planning (video anomaly detection literature) flags that most systems
respond to generic anomaly categories rather than learning site-specific
normality -- this is a minimal, honest attempt at the latter, not a claim
to have solved it.

Unification with human feedback (ADR-004): a correction doesn't just log
a flag, it directly tightens/loosens the expected range for that
(zone, hour) bucket -- so the system visibly adapts within the span of a
short demo, rather than requiring real multi-day history to show learning.
"""
from __future__ import annotations

from collections import defaultdict

from src.models import BaselineSignal


class BaselineTracker:
    def __init__(self) -> None:
        # key: (zone, hour) -> list of observed counts (rolling history)
        self._history: dict[tuple[str, int], list[int]] = defaultdict(list)

    def record_and_check(self, zone: str, hour: int, observed_count: int) -> BaselineSignal:
        history = self._history[(zone, hour)]
        if len(history) < 2:
            # Not enough history yet to call anything anomalous.
            expected = (0, max(observed_count, 1))
            is_anomalous = False
        else:
            lo, hi = min(history), max(history)
            # Small tolerance band around observed historical range.
            expected = (max(0, lo - 1), hi + 1)
            is_anomalous = not (expected[0] <= observed_count <= expected[1])

        history.append(observed_count)
        return BaselineSignal(
            zone=zone, hour=hour, expected_count_range=expected,
            observed_count=observed_count, is_anomalous=is_anomalous,
        )

    def apply_correction(self, zone: str, hour: int, corrected_as_normal_count: int) -> None:
        """A human marked a flagged event as actually-normal: widen the
        learned range for this bucket so the same pattern doesn't re-alert.
        This is the mechanism that makes the correction loop visibly change
        future behavior rather than just logging a complaint."""
        self._history[(zone, hour)].append(corrected_as_normal_count)
