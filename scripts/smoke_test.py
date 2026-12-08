#!/usr/bin/env python
"""Fast smoke test: verify the generation stack end-to-end with a tiny real clip.

This runs ACTUAL diffusion inference (not a mock) at the smallest setting, so a
pass means text-to-video works on this machine. Use --validate-only to just check
the most recent existing run instead of generating.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, generation, video_utils  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()

    print(f"device={config.get_device()}  base={config.BASE_MODEL}")

    if args.validate_only:
        mps = sorted(config.RUNS_DIR.glob("*/original.mp4"))
        assert mps, "no existing runs to validate"
        clip = mps[-1]
    else:
        out = generation.generate(
            prompt="cinematic close-up portrait of a fictional adult man, face clearly visible, front-facing, daylight",
            negative_prompt="multiple people, blurry, deformed",
            seed=7, steps=12, frames=8, width=256, height=256,
            out_dir=config.RUNS_DIR / "smoke",
        )
        clip = Path(out["original_mp4"])
        print(f"generated in {out['generation_seconds']}s -> {clip}")

    meta = video_utils.probe(clip)
    bright = video_utils.mean_brightness(clip)
    assert clip.exists() and clip.stat().st_size > 0, "no output file"
    assert meta["frame_count"] >= 8, f"too few frames: {meta}"
    assert bright > 5.0, f"clip looks black (brightness {bright})"
    print(f"OK: {meta['frame_count']}f {meta['width']}x{meta['height']} "
          f"@ {meta['fps']}fps, brightness {bright:.1f}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
