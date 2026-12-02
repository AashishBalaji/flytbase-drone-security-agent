"""
Closed verification loop.

This is the piece that makes the system actually agentic rather than a
classifier narrated by an LLM. On low confidence, the agent calls
`request_verification_pass`, which simulates the drone flying closer:
a second, higher-contrast synthetic frame is rendered for the same
(zone, ground-truth object) and re-run through the VLM. The result can
genuinely change the final verdict.

Honesty check locked into the design (raised explicitly during planning):
this tool must be able to *change* an outcome, not just confirm the first
pass every time -- otherwise it's agentic theater. test_scenarios.py
asserts this directly (test #10).
"""
from __future__ import annotations

from src.frame_generator import generate_verification_frame
from src.models import DetectionEvent, VerificationPass
from src.vlm import VLMBackend


def request_verification_pass(
    original: DetectionEvent,
    ground_truth_object_hint: str,
    vlm: VLMBackend,
) -> VerificationPass:
    """Render a less-ambiguous second frame and re-run the VLM on it.

    `ground_truth_object_hint` stands in for "the drone re-pointed its
    camera at the same physical spot" -- in the simulation we know what's
    actually there; a real drone would just fly closer and look again.
    """
    new_frame = generate_verification_frame(zone=original.zone, ground_truth_object=ground_truth_object_hint)
    new_output = vlm.describe(new_frame)

    outcome_changed = (new_output.object_type != original.object_type) or (
        new_output.confidence >= 0.6 > original.confidence
    )

    return VerificationPass(
        original_detection=original,
        new_frame_id=new_frame.frame_id,
        new_caption=new_output.caption,
        new_confidence=new_output.confidence,
        outcome_changed=outcome_changed,
    )
