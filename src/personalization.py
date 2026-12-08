"""Face-personalization adapter around FaceFusion's official headless-run entry point.

Reuses the upstream FaceFusion inference (vendor/facefusion) and its officially
supported, auto-downloaded swap model (default: inswapper_128). We never disable
safeguards and never remove provenance labels.

Input contract : source_photo (user's own face, local), target_video (generated MP4).
Output contract: dict with personalized_mp4 path, real timing, exit status, provider.
"""
from __future__ import annotations
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

from . import config

FACEFUSION_DIR = config.PROJECT_ROOT / "vendor" / "facefusion"
FACEFUSION_PY = config.PROJECT_ROOT / ".venv-face" / "bin" / "python"


def _env() -> dict:
    env = os.environ.copy()
    # Ensure Homebrew ffmpeg/ffprobe are discoverable by FaceFusion.
    env["PATH"] = "/opt/homebrew/bin:" + env.get("PATH", "")
    return env


def swap_face(
    source_photo: str | Path,
    target_video: str | Path,
    output_path: str | Path,
    swapper_model: str = "inswapper_128",
    execution_providers: str = "cpu",
    timeout: int = 900,
) -> dict:
    """Run FaceFusion headless-run to swap the source face onto the target video."""
    source_photo = Path(source_photo).resolve()
    target_video = Path(target_video).resolve()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not source_photo.exists():
        raise FileNotFoundError(f"source photo not found: {source_photo}")
    if not target_video.exists():
        raise FileNotFoundError(f"target video not found: {target_video}")

    # Safe, fully-argument-list command (no shell interpolation).
    cmd = [
        str(FACEFUSION_PY), "facefusion.py", "headless-run",
        "--source-paths", str(source_photo),
        "--target-path", str(target_video),
        "--output-path", str(output_path),
        "--processors", "face_swapper",
        "--face-swapper-model", swapper_model,
        "--execution-providers", execution_providers,
    ]

    t0 = time.time()
    proc = subprocess.run(
        cmd, cwd=str(FACEFUSION_DIR), env=_env(),
        capture_output=True, text=True, timeout=timeout,
    )
    swap_seconds = round(time.time() - t0, 2)

    ok = proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0
    return {
        "personalized_mp4": str(output_path) if ok else None,
        "swap_seconds": swap_seconds,
        "exit_code": proc.returncode,
        "face_swap_model": swapper_model,
        "face_swap_provider": execution_providers,
        "ok": ok,
        "stdout_tail": proc.stdout[-1500:] if proc.stdout else "",
        "stderr_tail": proc.stderr[-1500:] if proc.stderr else "",
        "cmd": " ".join(cmd),
    }
