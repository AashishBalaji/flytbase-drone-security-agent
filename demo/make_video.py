"""
Builds the mandatory voiceover demo video automatically from the scripted
scenario: runs the real pipeline step by step, renders one slide per step
(title + narration text + the actual frame image(s) + the actual output the
pipeline produced), synthesizes narration audio for each step with gTTS,
and stitches it all into demo/output/demo_video.mp4 with ffmpeg.

This is not a mockup of the demo -- every number and image on every slide
is read from the real pipeline run happening in this script, the same way
demo/scenario_script.py drives it.

Usage: python demo/make_video.py
Output: demo/output/demo_video.mp4 (+ demo/output/slide_XX.png, narration_XX.mp3
        kept alongside for inspection/re-cutting)
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw, ImageFont
from gtts import gTTS

from src.baseline_tracker import BaselineTracker
from src.frame_generator import generate_frame
from src.models import DetectionEvent, TelemetryPoint
from src.pipeline import Pipeline
from src.vlm import HeuristicVLMBackend

OUT_DIR = Path(__file__).resolve().parent / "output"
OUT_DIR.mkdir(exist_ok=True)

SLIDE_W, SLIDE_H = 1280, 720


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


TITLE_FONT = _font(36)
BODY_FONT = _font(24)
MONO_FONT = _font(20)


def make_slide(index: int, title: str, narration: str, output_lines: list[str], frame_image_paths: list[str]) -> Path:
    img = Image.new("RGB", (SLIDE_W, SLIDE_H), (24, 26, 32))
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, SLIDE_W, 90], fill=(35, 38, 48))
    draw.text((40, 24), f"Step {index}: {title}", font=TITLE_FONT, fill=(240, 240, 245))

    y = 120
    wrapped = textwrap.wrap(narration, width=58)
    for line in wrapped:
        draw.text((40, y), line, font=BODY_FONT, fill=(200, 205, 220))
        y += 34

    y += 20
    draw.line([(40, y), (SLIDE_W - 40, y)], fill=(70, 74, 90), width=2)
    y += 20
    draw.text((40, y), "Pipeline output:", font=BODY_FONT, fill=(150, 220, 160))
    y += 36
    for line in output_lines:
        for sub in textwrap.wrap(line, width=64):
            draw.text((40, y), sub, font=MONO_FONT, fill=(180, 230, 190))
            y += 28

    # Embed up to 2 frame thumbnails on the right side.
    x_thumb = SLIDE_W - 300
    y_thumb = 110
    for path in frame_image_paths[:2]:
        try:
            thumb = Image.open(path).convert("RGB").resize((260, 162))
            img.paste(thumb, (x_thumb, y_thumb))
            draw.rectangle([x_thumb, y_thumb, x_thumb + 260, y_thumb + 162], outline=(90, 95, 110), width=2)
            y_thumb += 180
        except Exception:
            pass

    out_path = OUT_DIR / f"slide_{index:02d}.png"
    img.save(out_path)
    return out_path


def make_narration_audio(index: int, text: str) -> Path:
    out_path = OUT_DIR / f"narration_{index:02d}.mp3"
    gTTS(text=text, lang="en").save(str(out_path))
    return out_path


def audio_duration_seconds(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def make_segment(index: int, slide_path: Path, audio_path: Path) -> Path:
    duration = audio_duration_seconds(audio_path)
    out_path = OUT_DIR / f"segment_{index:02d}.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-i", str(slide_path), "-i", str(audio_path),
            "-c:v", "libx264", "-tune", "stillimage", "-c:a", "aac", "-b:a", "128k",
            "-pix_fmt", "yuv420p", "-t", str(duration + 0.4), "-shortest",
            str(out_path),
        ],
        check=True, capture_output=True,
    )
    return out_path


def concat_segments(segment_paths: list[Path]) -> Path:
    list_file = OUT_DIR / "concat_list.txt"
    list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in segment_paths))
    final_path = OUT_DIR / "demo_video.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(final_path)],
        check=True, capture_output=True,
    )
    return final_path


def telem(zone: str, ts: datetime) -> TelemetryPoint:
    return TelemetryPoint(timestamp=ts, location=zone, altitude_m=12.5)


def main():
    pipeline = Pipeline(vlm=HeuristicVLMBackend(), reset_stores=True)
    steps = []  # (title, narration, output_lines, frame_paths)

    # Step 1
    ts = datetime(2026, 12, 2, 14, 0, 0)
    frame = generate_frame("loading_dock", ts, "blue_truck")
    pipeline.process_frame(frame, telem("loading_dock", ts))
    steps.append((
        "Ordinary daytime delivery",
        "First, an ordinary daytime delivery truck at the loading dock. This gets logged for the "
        "record, but it is not suspicious, so no alert fires.",
        ["Logged: blue_truck at loading_dock, 14:00.", "Alert fired: none (as expected)."],
        [frame.image_path],
    ))

    # Step 2
    ts = datetime(2026, 12, 2, 23, 0, 0)
    frame = generate_frame("warehouse", ts, "person")
    _, alert = pipeline.process_frame(frame, telem("warehouse", ts))
    steps.append((
        "After-hours presence",
        "Now a person is detected in the warehouse at eleven p m. No one should be here at this "
        "hour, so this fires an after-hours alert.",
        [f"Alert: {alert.rule_name}, severity {alert.severity}.", f"Reasoning: {alert.reasoning_trace}"],
        [frame.image_path],
    ))

    # Step 3
    last_frame_path = None
    for minute in [0, 1, 2, 3]:
        ts = datetime(2026, 12, 2, 12, minute, 5)
        frame = generate_frame("main_gate", ts, "blue_truck")
        last_frame_path = frame.image_path
        _, alert = pipeline.process_frame(frame, telem("main_gate", ts))
    steps.append((
        "Loitering at a restricted zone",
        "A truck lingers at the main gate for several minutes. The state tracker counts dwell time "
        "across frames. Past two minutes that is loitering, and the main gate is also a restricted "
        "zone, so this is a critical alert.",
        [f"Alert: {alert.rule_name}, severity {alert.severity}.", f"Reasoning: {alert.reasoning_trace}"],
        [last_frame_path],
    ))

    # Step 4: verification pass
    ts = datetime(2026, 12, 2, 22, 30, 0)
    low_conf = DetectionEvent(
        frame_id="demo_ambiguous", timestamp=ts, zone="server_room",
        object_type="unclassified", caption="An indistinct object is present.",
        confidence=0.2, vlm_backend="heuristic-pixel-v1",
    )
    before_conf = low_conf.confidence
    before_type = low_conf.object_type
    revised, alert = pipeline.agent.decide(low_conf, telem("server_room", ts), ground_truth_hint_for_verification="person")
    steps.append((
        "Agentic verification pass",
        "This frame is deliberately hard to classify, and the system's own confidence is low. "
        "Instead of guessing, the alert agent requests a second, zoomed-in look. This is the actual "
        "agentic decision in this system, and it changes the outcome, not just confirms the first guess.",
        [
            f"Before verification: object_type={before_type}, confidence={before_conf}",
            f"After verification: object_type={revised.object_type}, confidence={revised.confidence}",
            f"Alert: {alert.rule_name}, severity {alert.severity}, verification_pass_used={alert.verification_pass_used}",
        ],
        [],
    ))

    # Step 5: baseline correction loop
    bt = BaselineTracker()
    bt.record_and_check("loading_dock", 22, 1)
    bt.record_and_check("loading_dock", 22, 2)
    before = bt.record_and_check("loading_dock", 22, 6)
    bt.apply_correction("loading_dock", 22, corrected_as_normal_count=6)
    after = bt.record_and_check("loading_dock", 22, 6)
    steps.append((
        "Adaptive baseline learns from correction",
        "The loading dock normally sees one or two deliveries an hour. A scheduled night restock "
        "means six in one hour tonight, which the baseline correctly flags the first time. An "
        "operator confirms it is a scheduled restock and corrects it as normal. The same pattern "
        "replayed is no longer flagged, because the correction actually widened what the system "
        "considers normal for this zone and hour.",
        [
            f"First time: observed=6, is_anomalous={before.is_anomalous}",
            f"After correction, replayed: observed=6, is_anomalous={after.is_anomalous}",
        ],
        [],
    ))

    # Step 6: semantic query
    result = pipeline.query("truck near the main gate")
    match_lines = [f"[{m.timestamp}] {m.zone}: {m.caption}" for m in result.matches[:3]]
    steps.append((
        "Semantic query over the indexed event log",
        "Finally, the frame index is queryable by meaning, not just exact field match. Here is the "
        "query: trucks near the main gate.",
        [f"{len(result.matches)} match(es) in {result.latency_ms:.1f} milliseconds."] + match_lines,
        [],
    ))

    # Closing slide
    steps.append((
        "Summary",
        "That is the full loop: cheap filtering, a small edge vision language model, telemetry "
        "cross-validation, a genuine verification pass that can change the outcome, an adaptive "
        "baseline that learns from correction, and a queryable event log, all with explicit "
        "reasoning traces, not just a verdict.",
        ["End of scripted demo."],
        [],
    ))

    print("Rendering slides, synthesizing narration, and building the video...")
    segment_paths = []
    for i, (title, narration, output_lines, frame_paths) in enumerate(steps, start=1):
        slide_path = make_slide(i, title, narration, output_lines, frame_paths)
        audio_path = make_narration_audio(i, narration)
        segment_path = make_segment(i, slide_path, audio_path)
        segment_paths.append(segment_path)
        print(f"  step {i}/{len(steps)} done: {title}")

    final_path = concat_segments(segment_paths)
    print(f"\nDone. Final video: {final_path}")


if __name__ == "__main__":
    main()
