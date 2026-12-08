"""Video helpers: encode frames, probe metadata, sample frames, overlay label.

Uses imageio + the ffmpeg binary bundled by imageio-ffmpeg, so no system
ffmpeg install is required.
"""
from __future__ import annotations
import json
import subprocess
from pathlib import Path
from typing import List

import imageio_ffmpeg
import numpy as np


def ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def write_video(frames: List[np.ndarray], path: str | Path, fps: int = 8) -> Path:
    """Encode a list of HxWx3 uint8 frames to an MP4 (H.264, yuv420p)."""
    import imageio.v3 as iio
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.asarray(frames), fps=fps, codec="libx264",
                pixelformat="yuv420p", output_params=["-movflags", "+faststart"])
    return path


def probe(path: str | Path) -> dict:
    """Return real duration/fps/frame_count/resolution via the bundled ffprobe-less ffmpeg.

    imageio-ffmpeg ships ffmpeg (not ffprobe), so we read metadata with imageio.
    """
    import imageio.v3 as iio
    path = Path(path)
    meta = iio.immeta(path, plugin="FFMPEG")
    frames = iio.imread(path, plugin="FFMPEG", index=None)
    n = int(frames.shape[0])
    h, w = int(frames.shape[1]), int(frames.shape[2])
    fps = float(meta.get("fps", 0) or 0)
    return {
        "path": str(path),
        "frame_count": n,
        "width": w,
        "height": h,
        "fps": round(fps, 3) if fps else None,
        "duration_seconds": round(n / fps, 3) if fps else None,
        "size_bytes": path.stat().st_size,
    }


def sample_frames(path: str | Path, out_dir: str | Path, which=("first", "middle", "last")) -> dict:
    """Save first/middle/last frames as PNGs for inspection. Returns {name: pngpath}."""
    import imageio.v3 as iio
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = iio.imread(path, plugin="FFMPEG", index=None)
    n = frames.shape[0]
    idx = {"first": 0, "middle": n // 2, "last": n - 1}
    out = {}
    for name in which:
        i = idx[name]
        p = out_dir / f"{name}_frame_{i:03d}.png"
        iio.imwrite(p, frames[i])
        out[name] = str(p)
    return out


def mean_brightness(path: str | Path) -> float:
    """Mean pixel value (0-255). Used to detect all-black / failed decodes."""
    import imageio.v3 as iio
    frames = iio.imread(path, plugin="FFMPEG", index=None)
    return float(np.asarray(frames).mean())


def add_label(in_path: str | Path, out_path: str | Path, text: str = "AI-GENERATED") -> Path:
    """Burn a persistent provenance label into the bottom of the video."""
    in_path, out_path = Path(in_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    draw = (
        "drawbox=x=0:y=ih-26:w=iw:h=26:color=black@0.55:t=fill,"
        "drawtext=text='%s':x=(w-text_w)/2:y=h-20:fontsize=14:fontcolor=white@0.95"
        % text.replace(":", r"\:").replace("'", "")
    )
    cmd = [ffmpeg_exe(), "-y", "-i", str(in_path), "-vf", draw,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    return out_path
