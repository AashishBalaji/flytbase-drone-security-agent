"""
Tier-1 filter: a cheap, always-on check that decides whether a frame is
worth paying for a VLM call on. This is the piece that keeps the pipeline
from running a heavy model on every single frame -- directly motivated by
the bandwidth/compute-constraint research that shaped this design (see
docs/ADRs.md, ADR-001).

Here it's a trivial pixel-difference-from-background check (since frames
are synthetic), but the interface is what matters: in a real system this
slot is filled by a tiny motion/change detector, not a VLM.
"""
from __future__ import annotations

from PIL import Image

from src.models import SimulatedFrame

BACKGROUND = (60, 60, 65)
DIFF_THRESHOLD = 90  # kept consistent with vlm.py's classification threshold


def is_worth_analyzing(frame: SimulatedFrame) -> bool:
    img = Image.open(frame.image_path).convert("RGB")
    w, h = img.size
    region = img.crop((int(w * 0.3), int(h * 0.45), int(w * 0.7), int(h * 0.85)))
    pixels = list(region.get_flattened_data())
    fg_pixels = [p for p in pixels if sum(abs(c - b) for c, b in zip(p, BACKGROUND)) > DIFF_THRESHOLD]
    return len(fg_pixels) > 5
