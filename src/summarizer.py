"""
Bonus feature: one-sentence video/session summarization.

Takes the logged entries for a time window (or the whole log) and produces
a single human-readable sentence describing what happened -- the kind of
line an operator would want at the top of a shift report, without reading
every frame. Deliberately template-based and deterministic (no LLM call,
consistent with ADR-006's reproducibility stance) but driven by the real
counts in the log, not canned text.
"""
from __future__ import annotations

from collections import Counter
from typing import Optional

from src.models import LogEntry


def summarize(entries: list[LogEntry]) -> str:
    """Produce a single-sentence summary of a list of log entries."""
    if not entries:
        return "No activity was observed in this window."

    non_empty = [e for e in entries if e.object_type != "none"]
    if not non_empty:
        return f"No objects of interest were observed across {len(entries)} frames."

    object_counts = Counter(e.object_type for e in non_empty)
    zone_counts = Counter(e.zone for e in non_empty)
    alerts = [e for e in non_empty if e.is_alert]

    object_summary = ", ".join(f"{count} {obj.replace('_', ' ')}" for obj, count in object_counts.most_common())
    busiest_zone = zone_counts.most_common(1)[0][0]

    sentence = f"Observed {object_summary} across {len(non_empty)} frames, most active in {busiest_zone.replace('_', ' ')}"

    if alerts:
        severities = Counter(a.severity for a in alerts)
        sev_summary = ", ".join(f"{count} {sev}" for sev, count in severities.most_common())
        sentence += f", with {len(alerts)} alert(s) raised ({sev_summary})."
    else:
        sentence += ", with no alerts raised."

    return sentence


def summarize_window(event_log, start=None, end: Optional[object] = None) -> str:
    """Convenience wrapper: summarize everything in event_log after `start`
    (and, if given, before `end`)."""
    entries = event_log.after(start) if start else event_log.all_entries()
    if end:
        entries = [e for e in entries if e.timestamp <= end]
    return summarize(entries)
