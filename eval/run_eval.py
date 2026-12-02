"""
Eval harness: runs the VLM against ground-truth-labeled synthetic frames
and reports real numbers -- caption accuracy, latency, and alert
precision/recall -- instead of citing what VLMs can do in the abstract.

Usage:
    python eval/run_eval.py                 # HeuristicVLMBackend (fast, default)
    python eval/run_eval.py --real           # attempts Moondream2, falls back if unavailable

Locked success thresholds (from the plan):
    - Caption keyword-match accuracy >= 80%
    - Mean latency < 1000ms/frame on CPU
    - 100% recall / 0 false positives on the clean scripted alert set
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.frame_generator import generate_frame
from src.vlm import HeuristicVLMBackend, MoondreamVLMBackend, get_default_backend

# (zone, ground_truth_object, hour, expect_alert) -- the scripted ground truth set.
SCENARIOS = [
    ("main_gate", "blue_truck", 12, True),    # restricted zone -> always alerts
    ("warehouse", "blue_truck", 14, False),   # ordinary daytime delivery
    ("warehouse", "person", 23, True),        # after-hours presence
    ("loading_dock", "red_car", 9, False),
    ("server_room", "person", 3, True),       # restricted + after-hours
    ("north_fence", "blue_truck", 15, True),  # restricted zone, daytime
    ("warehouse", None, 10, False),           # empty scene
    ("loading_dock", "person", 11, False),
    ("warehouse", "red_car", 1, True),        # after-hours
    ("loading_dock", "blue_truck", 13, False),
]


def run(vlm, label: str) -> dict:
    correct_captions = 0
    latencies = []
    tp = fp = fn = tn = 0

    for zone, obj, hour, expect_alert in SCENARIOS:
        ts = datetime(2026, 12, 1, hour, 0, 0)
        frame = generate_frame(zone, ts, obj)
        t0 = time.perf_counter()
        out = vlm.describe(frame)
        latencies.append((time.perf_counter() - t0) * 1000)

        expected_keyword = (obj or "no").split("_")[0]
        if expected_keyword.lower() in out.caption.lower() or (obj is None and "no" in out.caption.lower()):
            correct_captions += 1

        # Use the same rule logic as the real pipeline for the alert check.
        from src.rules import check_after_hours, check_restricted_zone
        fired = check_restricted_zone(zone, out.object_type).fired or check_after_hours(hour, out.object_type).fired

        if expect_alert and fired:
            tp += 1
        elif expect_alert and not fired:
            fn += 1
        elif not expect_alert and fired:
            fp += 1
        else:
            tn += 1

    n = len(SCENARIOS)
    accuracy = correct_captions / n
    mean_latency = sum(latencies) / len(latencies)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0

    report = {
        "backend": label,
        "n_scenarios": n,
        "caption_accuracy": round(accuracy, 3),
        "mean_latency_ms": round(mean_latency, 1),
        "alert_precision": round(precision, 3),
        "alert_recall": round(recall, 3),
        "true_positives": tp, "false_positives": fp, "false_negatives": fn, "true_negatives": tn,
        "meets_locked_thresholds": {
            "accuracy_ge_80pct": accuracy >= 0.80,
            "latency_lt_1000ms": mean_latency < 1000,
            "recall_100pct_on_clean_set": recall == 1.0,
            "zero_false_positives": fp == 0,
        },
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="attempt Moondream2 instead of the heuristic backend")
    args = parser.parse_args()

    if args.real:
        print("Attempting to load Moondream2 (may download ~1.8B params on first run)...")
        vlm = get_default_backend(prefer_real=True)
        label = vlm.name
    else:
        vlm = HeuristicVLMBackend()
        label = vlm.name

    report = run(vlm, label)
    print(json.dumps(report, indent=2))

    out_path = Path(__file__).resolve().parent / f"eval_report_{label}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved to {out_path}")
