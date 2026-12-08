# Architecture

```mermaid
flowchart TD
  A[Text prompt + seed + preset] --> B[Generation adapter<br/>AnimateDiff · SD1.5 · diffusers · MPS]
  B --> C[Original generated MP4<br/>runs/job/original.mp4]
  D[Own photo - local, private] --> E[Personalization adapter<br/>FaceFusion headless-run · inswapper_128]
  C --> E
  E --> R[Raw swap MP4]
  R --> L[Provenance label burn-in<br/>AI-GENERATED · FACE-REPLACED]
  L --> F[Personalized MP4<br/>runs/job/personalized_labeled.mp4]
  C --> G[Compare + validate + metadata]
  F --> G
  G --> H[Run manifest + sampled frames + gallery]
```

## Adapter contracts
**Generation** (`src/generation.py`)
- in: `prompt, negative_prompt, seed, steps, frames, fps, width, height`
- out: `original.mp4` + measured `generation_seconds`, real device/dtype, actual
  resolution/frame count reached (after the 16 GB fallback ladder), brightness check.

**Personalization** (`src/personalization.py`)
- in: `source_photo` (local), `target_video`, `output_path`, `swapper_model`, `execution_providers`
- out: `personalized_raw.mp4` + `exit_code`, `swap_seconds`, `provider`, captured stdout/stderr.
- Mechanism: builds a **safe argument list** (no shell string interpolation) and runs
  FaceFusion's official `headless-run` as a subprocess in `.venv-face`, with Homebrew
  ffmpeg on `PATH`. Safeguards are never disabled.

## Decoupling & robustness
- UI (`app.py`) and models are decoupled: generation runs in-process (pipeline cached
  once); face swap runs in its **own** environment via subprocess.
- Unique per-job directories (`runs/<job_id>/`), subprocess **timeouts**, exit-status
  capture, output existence/decode/frame-count validation, mean-brightness black-frame
  guard, safe filenames.
- No shared ports with sibling projects (UI on **7871**); no public Gradio share link.
- `null` is used for unknown manifest values — never invented numbers.

## Data flow on disk
```
runs/<job_id>/
  original.mp4                 # text-to-video output
  personalized_raw.mp4         # FaceFusion swap (unlabelled)
  personalized_labeled.mp4     # final export with burned-in AI label
  frames_original/*.png        # first/middle/last frames
  frames_personalized/*.png
  manifest.json                # full reproducible record
```
