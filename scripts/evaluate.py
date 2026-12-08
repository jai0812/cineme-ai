#!/usr/bin/env python
"""Aggregate real metrics from run manifests. No fabricated numbers — everything
is read back from the actual output files and measured timings.

Writes results/evaluation.json and prints a summary table.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, video_utils  # noqa: E402


def evaluate_run(m: dict) -> dict:
    row = {
        "job_id": m.get("job_id"),
        "preset": m.get("preset"),
        "stage": m.get("stage"),
        "device": m.get("device"),
        "dtype": m.get("dtype"),
        "seed": m.get("seed"),
        "steps": m.get("steps"),
        "generation_seconds": m.get("generation_seconds"),
        "swap_seconds": m.get("swap_seconds"),
        "face_swap_model": m.get("face_swap_model"),
    }
    # Re-probe actual files (ground truth, not the manifest's cached copy).
    for role, key in (("original", "original_output"), ("personalized", "personalized_output")):
        rel = m.get(key)
        if rel and (config.PROJECT_ROOT / rel).exists():
            meta = video_utils.probe(config.PROJECT_ROOT / rel)
            row[f"{role}_resolution"] = f"{meta['width']}x{meta['height']}"
            row[f"{role}_frames"] = meta["frame_count"]
            row[f"{role}_fps"] = meta["fps"]
            row[f"{role}_duration_s"] = meta["duration_seconds"]
            row[f"{role}_size_kb"] = round(meta["size_bytes"] / 1024, 1)
            row[f"{role}_mean_brightness"] = round(video_utils.mean_brightness(config.PROJECT_ROOT / rel), 2)
        else:
            row[f"{role}_resolution"] = None
    return row


def main():
    rows = []
    for mp in sorted(config.RUNS_DIR.glob("*/manifest.json")):
        try:
            rows.append(evaluate_run(json.loads(mp.read_text())))
        except Exception as e:
            print(f"skip {mp}: {e}")
    out = config.RESULTS_DIR / "evaluation.json"
    out.write_text(json.dumps(rows, indent=2))

    print(f"\n=== CineMe AI — evaluation ({len(rows)} run(s)) ===")
    for r in rows:
        print(f"\njob {r['job_id']}  [{r['stage']}]  preset={r['preset']}  seed={r['seed']}")
        print(f"  device={r['device']} dtype={r['dtype']} steps={r['steps']}")
        if r.get("original_resolution"):
            print(f"  ORIGINAL     : {r['original_resolution']} {r.get('original_frames')}f "
                  f"@ {r.get('original_fps')}fps = {r.get('original_duration_s')}s "
                  f"| gen {r['generation_seconds']}s | {r.get('original_size_kb')}KB "
                  f"| brightness {r.get('original_mean_brightness')}")
        if r.get("personalized_resolution"):
            print(f"  PERSONALIZED : {r['personalized_resolution']} {r.get('personalized_frames')}f "
                  f"| swap {r['swap_seconds']}s ({r.get('face_swap_model')}) "
                  f"| {r.get('personalized_size_kb')}KB | brightness {r.get('personalized_mean_brightness')}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
