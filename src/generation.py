"""Text-to-video generation adapter (AnimateDiff over a photorealistic SD1.5 base).

Why AnimateDiff and not Wan2.1 / LTX-Video: on this 16 GB unified-memory Apple
Silicon machine, Wan2.1-T2V-1.3B needs a ~22.7 GB umt5-xxl text encoder (~29 GB
download; ~11 GB resident in bf16) and LTX-Video a ~19 GB T5-XXL encoder — neither
fits the memory/time budget. AnimateDiff uses a small CLIP text encoder and an
SD1.5 backbone (~5-6 GB total), runs on MPS, and is genuine text-to-video
diffusion inference. See docs/model-provenance.md.

Input contract : prompt (str), optional negative_prompt, seed, steps, frames,
                 fps, width, height.
Output contract: dict with original_mp4 path, real timing and run parameters.
"""
from __future__ import annotations
import time
from pathlib import Path
from typing import Optional

import torch

from . import config
from . import video_utils

_PIPE = None  # cached pipeline (load once)


def _dtype_for(device: str):
    # float16 on MPS: fp32 blows past 16 GB unified memory during attention.
    # SD1.5's VAE decodes fine in fp16 (the black-frame issue is an SDXL-VAE problem).
    return torch.float32 if device == "cpu" else torch.float16


def load_pipeline(device: Optional[str] = None):
    """Load and cache the AnimateDiff pipeline. Downloads weights on first call."""
    global _PIPE
    if _PIPE is not None:
        return _PIPE
    from diffusers import AnimateDiffPipeline, MotionAdapter, DDIMScheduler

    device = device or config.get_device()
    dtype = _dtype_for(device)

    adapter = MotionAdapter.from_pretrained(config.MOTION_ADAPTER, torch_dtype=dtype)
    pipe = AnimateDiffPipeline.from_pretrained(
        config.BASE_MODEL, motion_adapter=adapter, torch_dtype=dtype
    )
    # Scheduler config recommended by the AnimateDiff diffusers docs.
    pipe.scheduler = DDIMScheduler.from_config(
        pipe.scheduler.config,
        clip_sample=False,
        beta_schedule="linear",
        timestep_spacing="linspace",
        steps_offset=1,
    )
    pipe = pipe.to(device)
    # Memory-savers. NOTE: attention_slicing(1) is pathologically slow on MPS
    # (floods it with tiny matmuls), so we control memory via resolution + fp16
    # instead, and only slice/tile the VAE decode.
    for enable in (
        lambda: pipe.vae.enable_slicing(),
        lambda: pipe.vae.enable_tiling(),
    ):
        try:
            enable()
        except Exception:
            pass
    _PIPE = pipe
    return pipe


def generate(
    prompt: str,
    negative_prompt: str = "",
    seed: int = 42,
    steps: int = 18,
    frames: int = 16,
    fps: int = 8,
    width: int = 256,
    height: int = 256,
    out_dir: str | Path = None,
    device: Optional[str] = None,
    progress=None,
) -> dict:
    """Run one text-to-video job. Returns a dict of real paths + measured timing.

    On MPS out-of-memory, automatically steps down resolution then frame count so a
    real clip still lands within 16 GB unified memory.
    """
    device = device or config.get_device()
    pipe = load_pipeline(device)
    out_dir = Path(out_dir or (config.RUNS_DIR / "tmp"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # (width, height, frames) fallback ladder for 16 GB unified memory.
    ladder = [(width, height, frames), (256, 256, frames), (256, 256, 8), (224, 224, 8)]
    attempt_warnings = []

    result = None
    gen_seconds = None
    used_w, used_h, used_f = width, height, frames
    for (w, h, f) in ladder:
        try:
            if device == "mps":
                torch.mps.empty_cache()
            generator = torch.Generator(device="cpu").manual_seed(int(seed))
            t0 = time.time()
            result = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                num_frames=f,
                num_inference_steps=steps,
                guidance_scale=7.5,
                width=w,
                height=h,
                generator=generator,
            )
            gen_seconds = round(time.time() - t0, 2)
            used_w, used_h, used_f = w, h, f
            break
        except RuntimeError as e:
            msg = str(e)
            if "buffer size" in msg or "out of memory" in msg.lower() or "MPS" in msg:
                attempt_warnings.append(f"OOM at {w}x{h}x{f}f: {msg[:80]}")
                continue
            raise
    if result is None:
        raise RuntimeError("Generation failed at all fallback resolutions: " + "; ".join(attempt_warnings))

    width, height, frames = used_w, used_h, used_f
    pil_frames = result.frames[0]
    import numpy as np
    np_frames = [np.asarray(f) for f in pil_frames]

    mp4 = out_dir / "original.mp4"
    video_utils.write_video(np_frames, mp4, fps=fps)

    brightness = video_utils.mean_brightness(mp4)
    warnings = list(attempt_warnings)
    if brightness < 5.0:
        warnings.append(f"Low mean brightness ({brightness:.2f}) — possible black/failed decode.")

    return {
        "original_mp4": str(mp4),
        "generation_seconds": gen_seconds,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": int(seed),
        "steps": steps,
        "frames": frames,
        "fps": fps,
        "width": width,
        "height": height,
        "guidance_scale": 7.5,
        "device": device,
        "dtype": str(_dtype_for(device)).replace("torch.", ""),
        "backend": "AnimateDiff (diffusers)",
        "checkpoint_id": config.BASE_MODEL,
        "motion_adapter": config.MOTION_ADAPTER,
        "mean_brightness": round(brightness, 2),
        "warnings": warnings,
    }
