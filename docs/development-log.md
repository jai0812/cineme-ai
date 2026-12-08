# Development Log — CineMe AI (contemporaneous)

All times US/Eastern, 2026-12-07. Deadline 21:30 ET.

## 20:04 — Hardware gate (M0)
Inspected machine: Apple **M5**, **16 GB** unified memory, macOS 26.5.2, arm64,
Metal 4, no CUDA, 288 GB free. Found: no torch/diffusers, **no ffmpeg**, no conda,
no ComfyUI, no FaceFusion. Python 3.12.16 available at `~/.local/bin/python3.12`
(system `python3` is 3.15.2 — too new for torch wheels). HF cache held only sibling
projects' Whisper/Kokoro (left untouched). Network to HF OK.

## 20:05 — Env + route
Created `.venv-gen` (py3.12). Started background install: torch 2.15.0,
torchvision 0.29.2, diffusers 0.43.0, transformers 5.27.0, accelerate, safetensors,
huggingface_hub, imageio, imageio-ffmpeg, opencv, gradio. Scaffolded project, git
init, `.gitignore`.

## 20:07 — Measured Wan2.1 / LTX download sizes
Via HF API: Wan2.1-T2V-1.3B-Diffusers ≈ **29 GB** (umt5-xxl encoder 22.7 GB);
LTX-Video diffusers ≈ **28 GB** (T5-XXL ≈ 19 GB). Neither fits 16 GB RAM / time
budget. Decision (user-confirmed): **AnimateDiff** local route. Documented in
`docs/model-provenance.md`.

## 20:12 — Stack verified
torch MPS available=True; diffusers AnimateDiff imports OK; imageio-ffmpeg ships an
ffmpeg binary. Wrote `src/config.py`, `src/video_utils.py`, `src/manifest.py`,
`src/generation.py`, `scripts/generate.py`, `configs/presets.json`.

## 20:15 — First generation attempt
`generate.py --preset campus --seed 42`. Weights downloaded (15 files, 67 s).
Crash: `enable_vae_slicing` removed in diffusers 0.43 → **fixed** to
`pipe.vae.enable_slicing()`.

## 20:18 — Second attempt → MPS OOM
fp32 384²×16f tried to allocate a single **16 GiB** attention buffer →
`RuntimeError: Invalid buffer size`. **Fixed**: switch to fp16, force
`enable_attention_slicing(1)` + VAE slicing/tiling, add automatic resolution
fallback ladder (384²→320²→256²→256²@8f) in `src/generation.py`.

## 20:16–20:20 — Face-swap environment (parallel)
Cloned FaceFusion **3.9.2** (`decc6c9`) to `vendor/`; installed its requirements in
isolated `.venv-face` (onnxruntime 1.31.0, etc.). Confirmed FaceFusion calls
`ffmpeg`+`ffprobe` via PATH. Installed **FFmpeg 9.1** via Homebrew (trusted source,
user-level) to satisfy that dependency. Wrote `src/personalization.py` (safe
arg-list wrapper around official `headless-run`) and `scripts/personalize.py`.

## 20:22–20:27 — MPS stall diagnosed + fixed (M1)
First denoise stalled at step 0 for ~6 min at 4% CPU: `enable_attention_slicing(1)`
floods MPS with tiny matmuls. Removed it; control memory via fp16 + 256² instead.
Also switched `video_utils` reads from the (uninstalled) `pyav` plugin to the
bundled `FFMPEG` plugin.

## 20:27 — ✅ Real text-to-video clip (M1 COMPLETE)
`generate.py --preset campus --seed 42 --steps 18 --frames 16 --width 256`:
**16 frames, 256×256, 8 fps = 2.0 s, generated in 31.24 s on MPS (fp16)**,
mean brightness 83.3 (non-black), no warnings. Manifest written to
`runs/job_20261207_202733_a5cdb6/manifest.json`. This is genuine AnimateDiff
diffusion inference — not stills/stock/slideshow.

## 20:28 — App, UI, tests, docs
Wrote `app.py` (Gradio studio, port 7871 — builds clean, serves HTTP 200),
`scripts/evaluate.py`, `scripts/smoke_test.py`, `tests/test_core.py` (**9 passed**),
plus README, environment, architecture, limitations, evaluation, deployment docs and
the presentation narration + checklist. Pinned `requirements-gen.txt` /
`requirements-face.txt`.

## 20:33 — ✅ Face-swap pipeline validated (M2 mechanics)
Ran `personalize.py` end-to-end with a **throwaway** face (a generated frame) to
force FaceFusion's model download and prove the swap: FaceFusion 3.9.2
`headless-run` + `inswapper_128` (cpu) swapped all 16 frames and produced a labelled
MP4 in **47.21 s**. Then **deleted** the smoke outputs and reset the manifest's
personalization/consent fields to `null` (that face was not the user's — no false
consent claim kept). Real personalized output pending the user's own photo.

## 20:35 — ✅ Real personalized clip (M2 COMPLETE)
User provided their own photo (clear, front-facing; consent confirmed). Saved to
`private/myface.jpg` (gitignored, local only). Ran `personalize.py` with it:
FaceFusion `inswapper_128` (cpu) swapped the face onto all 16 frames in **18.44 s**,
burned in the "AI-GENERATED · FACE-REPLACED" label. Verified the face actually
changed (mean abs pixel diff 8.46 on the middle frame; no FaceFusion errors).
Manifest updated with real swap metadata + source consent.

## 20:36 — Evaluation + hygiene
`evaluate.py`: ORIGINAL 256² 16f@8fps 2.0s, gen 31.24s, brightness 83.3 →
PERSONALIZED same dims, swap 18.44s, brightness 80.2. Wrote `results/evaluation.json`,
filled `docs/evaluation.md`. Confirmed git excludes `private/`, `models/`, venvs,
`vendor/`, and all media. Committing source.

<!-- subsequent entries appended as stages complete -->
