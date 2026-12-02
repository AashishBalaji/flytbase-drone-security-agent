"""
Bonus feature: follow-up Q&A over the event log + semantic index.

Not a full open-domain LLM Q&A system -- a small, honest router over
questions the logged data can actually answer, consistent with the rest of
this build's "deterministic path implements the real contract" philosophy
(ADR-006). It answers from the actual stored data, not from a guess, and
says so plainly when a question needs data this system doesn't have.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.event_log import EventLog
from src.indexer import FrameIndex


@dataclass
class QAAnswer:
    question: str
    answer: str
    matched_entries: int


def answer_question(question: str, event_log: EventLog, index: FrameIndex) -> QAAnswer:
    q = question.lower().strip()

    # "how many alerts ..." / "any alerts ..."
    if "alert" in q and ("how many" in q or "any" in q or "were there" in q):
        alerts = event_log.alerts()
        if not alerts:
            return QAAnswer(question, "No alerts were logged.", 0)
        by_rule = {}
        for a in alerts:
            by_rule[a.rule_name] = by_rule.get(a.rule_name, 0) + 1
        breakdown = ", ".join(f"{count} {rule}" for rule, count in by_rule.items())
        return QAAnswer(question, f"{len(alerts)} alert(s) were logged: {breakdown}.", len(alerts))

    # "how many <object> ..."
    m = re.search(r"how many (\w+)", q)
    if m:
        candidate = m.group(1)
        matches = [e for e in event_log.all_entries() if candidate in e.object_type]
        if matches:
            return QAAnswer(question, f"{len(matches)} entries matched object type containing '{candidate}'.", len(matches))

    # "when was the last/first <object/zone>..."
    if "last" in q or "most recent" in q:
        entries = sorted(event_log.all_entries(), key=lambda e: e.timestamp)
        if entries:
            last = entries[-1]
            return QAAnswer(
                question,
                f"The most recent logged entry was at {last.timestamp}: {last.caption}",
                1,
            )

    # Fallback: semantic search over the caption index.
    result = index.query(question, n_results=5)
    if result.matches:
        lines = "; ".join(f"[{m.timestamp}] {m.caption}" for m in result.matches[:3])
        return QAAnswer(question, f"Closest matching logged events: {lines}", len(result.matches))

    return QAAnswer(
        question,
        "I don't have logged data that answers this. The system can answer "
        "questions about alert counts, object counts, the most recent event, "
        "or free-text descriptions of what was seen.",
        0,
    )
