#!/usr/bin/env python
"""Generate one text-to-video clip from a preset (or custom prompt) + write a manifest.

Usage:
  python scripts/generate.py --preset campus --seed 42
  python scripts/generate.py --prompt "..." --steps 22 --frames 16
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, generation, manifest, video_utils  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None, help="preset key from configs/presets.json")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--negative", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=22)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    args = ap.parse_args()

    presets = config.load_presets()
    if args.preset:
        p = presets[args.preset]
        prompt = args.prompt or p["prompt"]
        negative = args.negative if args.negative is not None else p["negative_prompt"]
    else:
        prompt = args.prompt or presets["campus"]["prompt"]
        negative = args.negative if args.negative is not None else presets["campus"]["negative_prompt"]

    job_id = manifest.new_job_id()
    job_dir = config.RUNS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    m = manifest.base_manifest(job_id)
    m["preset"] = args.preset

    print(f"[generate] job={job_id} device={config.get_device()}", flush=True)
    print(f"[generate] prompt={prompt[:80]}...", flush=True)

    res = generation.generate(
        prompt=prompt, negative_prompt=negative, seed=args.seed,
        steps=args.steps, frames=args.frames, fps=args.fps,
        width=args.width, height=args.height, out_dir=job_dir,
    )

    meta = video_utils.probe(res["original_mp4"])
    frames_dir = job_dir / "frames_original"
    sampled = video_utils.sample_frames(res["original_mp4"], frames_dir)

    m.update({
        "stage": "generated",
        "backend": res["backend"],
        "checkpoint_id": res["checkpoint_id"],
        "motion_adapter": res["motion_adapter"],
        "prompt": prompt,
        "negative_prompt": negative,
        "seed": res["seed"],
        "width": res["width"],
        "height": res["height"],
        "frame_count": meta["frame_count"],
        "fps": meta["fps"],
        "steps": res["steps"],
        "guidance_scale": res["guidance_scale"],
        "device": res["device"],
        "dtype": res["dtype"],
        "generation_seconds": res["generation_seconds"],
        "original_output": str(Path(res["original_mp4"]).relative_to(config.PROJECT_ROOT)),
        "original_output_metadata": meta,
        "warnings": res["warnings"],
    })
    m["sampled_frames_original"] = {k: str(Path(v).relative_to(config.PROJECT_ROOT)) for k, v in sampled.items()}

    mpath = job_dir / "manifest.json"
    manifest.save(m, mpath)

    print(f"[generate] DONE in {res['generation_seconds']}s", flush=True)
    print(f"[generate] video: {res['original_mp4']}", flush=True)
    print(f"[generate] mean_brightness: {res['mean_brightness']}", flush=True)
    print(f"[generate] metadata: {meta}", flush=True)
    print(f"[generate] manifest: {mpath}", flush=True)
    if res["warnings"]:
        print(f"[generate] WARNINGS: {res['warnings']}", flush=True)


if __name__ == "__main__":
    main()
