"""
VLM backend abstraction.

Locked design decision (see docs/ADRs.md, ADR-002): Moondream2 is the
primary backend -- a small (~1.8B param), CPU-runnable, open-weight VLM
specifically built for the edge-deployment niche this assignment targets.
It is wrapped behind `VLMBackend` so it can be swapped for a hosted API
with a one-line change, which is itself the documented mitigation for
local-setup risk (see README "Environment risk" section).

A `HeuristicVLMBackend` is kept as a fast, always-available fallback and
as the ground-truth generator the eval harness scores the real VLM against.
It is never used to fake results in the final demo; it exists so the
pipeline degrades gracefully instead of failing outright if the real model
can't load in a given environment (no GPU, slow download, etc).
"""
from __future__ import annotations

import colorsys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL import Image

from src.models import SimulatedFrame


@dataclass
class VLMOutput:
    object_type: str
    caption: str
    confidence: float
    latency_ms: float
    backend_name: str


class VLMBackend(ABC):
    name: str

    @abstractmethod
    def describe(self, frame: SimulatedFrame) -> VLMOutput: ...


class HeuristicVLMBackend(VLMBackend):
    """Deterministic pixel-based captioner: no neural net, just color/shape
    analysis of the rendered PNG. Used as a guaranteed-available fallback
    and as the basis for synthetic ground truth in the eval harness."""

    name = "heuristic-pixel-v1"

    def describe(self, frame: SimulatedFrame) -> VLMOutput:
        t0 = time.perf_counter()
        img = Image.open(frame.image_path).convert("RGB")
        obj, conf = self._classify(img)
        caption = self._caption_for(obj, frame.zone)
        latency_ms = (time.perf_counter() - t0) * 1000
        return VLMOutput(object_type=obj, caption=caption, confidence=conf,
                          latency_ms=latency_ms, backend_name=self.name)

    @staticmethod
    def _classify(img: Image.Image) -> tuple[str, float]:
        # Sample the central/foreground region and compare against known
        # object colors. Low saturation / faint pixels => low confidence,
        # which is exactly the "ambiguous frame" case the verification
        # loop is designed to resolve.
        w, h = img.size
        region = img.crop((int(w * 0.3), int(h * 0.45), int(w * 0.7), int(h * 0.85)))
        pixels = list(region.get_flattened_data())
        bg = (60, 60, 65)
        # Threshold tuned to exclude the rendered ground-plane color (diff ~55
        # from bg) while still catching all three object palette colors
        # (diff >= 175). A looser threshold here was pulling ground pixels
        # into the "foreground" average and corrupting classification.
        fg_pixels = [p for p in pixels if sum(abs(c - b) for c, b in zip(p, bg)) > 90]
        if not fg_pixels:
            return "none", 0.95

        avg = tuple(sum(c[i] for c in fg_pixels) / len(fg_pixels) for i in range(3))
        r, g, b = avg
        h_, s_, v_ = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        saturation_conf = min(1.0, s_ * 1.3)

        if b > r and b > g:
            obj = "blue_truck"
        elif r > 150 and g > 120 and b < 100:
            obj = "person"
        elif r > g and r > b:
            obj = "red_car"
        else:
            obj = "unclassified"

        return obj, round(max(0.2, min(0.97, saturation_conf)), 2)

    @staticmethod
    def _caption_for(obj: str, zone: str) -> str:
        if obj == "none":
            return f"No notable object visible in {zone}."
        if obj == "unclassified":
            return f"An indistinct object is present near {zone}; appearance unclear."
        label = obj.replace("_", " ")
        return f"A {label} is visible at {zone}."


class MoondreamVLMBackend(VLMBackend):
    """Real neural VLM, loaded lazily so import-time cost is zero until used."""

    name = "moondream2"

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Deliberately NOT pinned to an old revision (ADR-002 update): the
        # 2024-08-26 revision this was originally pinned to predates a fix
        # the maintainer later shipped ("Fix the issue on latest
        # transformers update") for exactly the AttributeError this
        # project hit against transformers 5.x. The unpinned default now
        # loads correctly; pinning to the *old* revision was the actual
        # bug, not the version mismatch itself.
        model_id = "vikhyatk/moondream2"
        self._model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
        self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    def describe(self, frame: SimulatedFrame) -> VLMOutput:
        t0 = time.perf_counter()
        self._ensure_loaded()
        img = Image.open(frame.image_path).convert("RGB")
        enc_image = self._model.encode_image(img)
        caption = self._model.answer_question(
            enc_image,
            "Describe any vehicle or person visible in this security camera frame in one short sentence.",
            self._tokenizer,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        obj, conf = self._infer_object_and_confidence(caption)
        return VLMOutput(object_type=obj, caption=caption, confidence=conf,
                          latency_ms=latency_ms, backend_name=self.name)

    @staticmethod
    def _infer_object_and_confidence(caption: str) -> tuple[str, float]:
        c = caption.lower()
        # Negation must be checked FIRST. "There is no vehicle or person
        # visible" contains the literal substring "vehicle" -- checking
        # object keywords before negation phrases caused exactly this
        # caption to be misclassified as a high-confidence vehicle
        # detection (found by actually running this against the real
        # model on real frames, not by any test -- no test asserted on
        # this specific phrasing).
        negation_markers = ("no ", "not visible", "nothing", "empty", "none visible", "isn't any", "is not any")
        if any(marker in c for marker in negation_markers):
            return "none", 0.9
        if "truck" in c or "vehicle" in c or "car" in c:
            return ("blue_truck" if "blue" in c else "red_car" if "red" in c else "vehicle"), 0.85
        if "person" in c or "human" in c or "individual" in c:
            return "person", 0.8
        return "unclassified", 0.4


def get_default_backend(prefer_real: bool = True) -> VLMBackend:
    """Single swap point: this is the one line that changes if Moondream2
    can't load in a given environment, or if a hosted API is substituted."""
    if not prefer_real:
        return HeuristicVLMBackend()
    try:
        backend = MoondreamVLMBackend()
        backend._ensure_loaded()
        return backend
    except Exception:
        # Documented, deliberate degradation -- see README "Environment risk".
        return HeuristicVLMBackend()
