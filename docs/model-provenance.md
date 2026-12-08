# Model Provenance & Route Selection

## Hardware (measured, first action)
| Item | Value |
|------|-------|
| Machine | Apple **M5**, macOS 26.5.2 (Darwin 25.5.0), arm64 |
| Unified memory | **16 GB** (shared CPU/GPU) |
| GPU | Apple M5, Metal 4; PyTorch **MPS** backend available |
| CUDA | none |
| Disk free | ~288 GB |
| Python | 3.12.16 (isolated venvs); system `python3` is 3.15.2 (no torch wheels) |
| FFmpeg at start | **absent** → installed FFmpeg 9.1 via Homebrew (FaceFusion needs ffmpeg+ffprobe) |
| Pre-cached models | none relevant (sibling projects' Whisper/Kokoro left untouched) |

## Route decision
The assignment suggested **Wan2.1-T2V-1.3B** and **LTX-Video**. We measured their
real download/memory footprint via the Hugging Face API:

| Engine | Text encoder | Min. download | Resident (bf16) | Fits 16 GB in time budget? |
|--------|-------------|---------------|-----------------|-----------------------------|
| Wan2.1-T2V-1.3B-Diffusers | umt5-xxl, **22.7 GB** (fp32, 5 shards) | **~29 GB** | ~11 GB encoder + ~2.6 GB transformer | **No** |
| LTX-Video (diffusers) | T5-XXL, **~19 GB** | **~28 GB** | ~10 GB encoder + ~7.7 GB transformer | **No** |
| **AnimateDiff (SD1.5 + motion v3)** | CLIP, ~0.25 GB | **~5–6 GB** | ~3–4 GB fp16 | **Yes** |

On 16 GB unified memory, holding an 11 GB+ T5/umt5 text encoder alongside the
transformer and VAE is not feasible, and a ~29 GB download does not fit the
~80-minute budget remaining at the hardware gate. This is exactly the
"text-encoder / offload-RAM" constraint the brief flags for Apple hardware.

**Chosen engine: AnimateDiff** — a published, free, genuine text-to-video diffusion
method (ICLR 2024). It animates a photorealistic SD1.5 backbone with a motion
adapter, uses a small CLIP text encoder, fits 16 GB, runs on Apple MPS, and
produces a clear front-facing human face (ideal for the face-swap stage). The user
explicitly chose this route over gambling on Wan/LTX or a hosted notebook.

This satisfies the hard requirement — *actually run a free text-to-video model* —
with real diffusion inference, not stills, slideshow, stock footage, or
image-to-video.

## Models used (exact ids)
| Role | Identifier | License | Source |
|------|-----------|---------|--------|
| Motion adapter | `guoyww/animatediff-motion-adapter-v1-5-3` | Apache-2.0 | HF Hub |
| SD1.5 backbone | `emilianJR/epiCRealism` | CreativeML OpenRAIL-M | HF Hub |
| Face swap | `inswapper_128` via FaceFusion 3.9.2 (`decc6c9`) | OpenRAIL-AS | FaceFusion assets |

## Generation settings (defaults)
fp16 · DDIMScheduler (linear beta, linspace) · guidance 7.5 · 20 steps · 16 frames
· 8 fps (= 2.0 s) · attention slicing + VAE slicing/tiling · seed recorded per run.
Resolution uses a 16 GB fallback ladder: **384² → 320² → 256² → 256²@8f**; the actual
resolution/frame count reached is recorded in each run manifest.

## Reproducibility
- Exact commands: `README.md` and `docs/development-log.md`.
- Pinned dependencies: `docs/environment.md`.
- Per-run parameters, timing, device and output metadata: `runs/<job_id>/manifest.json`.
