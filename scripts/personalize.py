#!/usr/bin/env python
"""Replace the generated person's face with the user's own photo (FaceFusion).

Usage:
  python scripts/personalize.py --job job_XXXX --source private/myface.jpg
  python scripts/personalize.py --target runs/.../original.mp4 --source private/myface.jpg
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, personalization, manifest, video_utils  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default=None, help="job id under runs/")
    ap.add_argument("--target", default=None, help="explicit target MP4 (overrides --job)")
    ap.add_argument("--source", required=True, help="path to the user's own face photo")
    ap.add_argument("--provider", default="cpu", choices=["cpu", "coreml"])
    ap.add_argument("--model", default="inswapper_128")
    ap.add_argument("--no-label", action="store_true", help="skip burning AI label (not recommended)")
    args = ap.parse_args()

    if args.job:
        job_dir = config.RUNS_DIR / args.job
        mpath = job_dir / "manifest.json"
        m = json.loads(mpath.read_text()) if mpath.exists() else manifest.base_manifest(args.job)
        target = args.target or str(job_dir / "original.mp4")
    else:
        target = args.target
        job_dir = Path(target).resolve().parent
        mpath = job_dir / "manifest.json"
        m = json.loads(mpath.read_text()) if mpath.exists() else manifest.base_manifest(job_dir.name)

    raw_out = job_dir / "personalized_raw.mp4"
    print(f"[personalize] source={args.source} target={target}", flush=True)
    print(f"[personalize] running FaceFusion ({args.model}, {args.provider})...", flush=True)

    res = personalization.swap_face(
        source_photo=args.source, target_video=target, output_path=raw_out,
        swapper_model=args.model, execution_providers=args.provider,
    )
    if not res["ok"]:
        print(f"[personalize] FAILED exit={res['exit_code']}", flush=True)
        print("STDERR:\n" + res["stderr_tail"], flush=True)
        print("STDOUT:\n" + res["stdout_tail"], flush=True)
        sys.exit(2)

    # Burn provenance label into final export (keep raw swap unlabelled on disk too).
    final_out = job_dir / "personalized_labeled.mp4"
    if args.no_label:
        final_out = raw_out
    else:
        video_utils.add_label(raw_out, final_out, "AI-GENERATED  •  FACE-REPLACED")

    meta = video_utils.probe(final_out)
    frames_dir = job_dir / "frames_personalized"
    sampled = video_utils.sample_frames(final_out, frames_dir)

    m.update({
        "stage": "personalized",
        "face_swap_model": res["face_swap_model"],
        "face_swap_provider": res["face_swap_provider"],
        "swap_seconds": res["swap_seconds"],
        "personalized_output": str(final_out.relative_to(config.PROJECT_ROOT)),
        "personalized_output_metadata": meta,
        "source_consent": "user-confirmed: own photo, used locally with consent",
    })
    m["sampled_frames_personalized"] = {k: str(Path(v).relative_to(config.PROJECT_ROOT)) for k, v in sampled.items()}
    manifest.save(m, mpath)

    print(f"[personalize] DONE in {res['swap_seconds']}s", flush=True)
    print(f"[personalize] output: {final_out}", flush=True)
    print(f"[personalize] metadata: {meta}", flush=True)
    print(f"[personalize] manifest: {mpath}", flush=True)


if __name__ == "__main__":
    main()
