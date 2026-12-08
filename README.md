# 🎬 CineMe AI — Personalized Cinematic Video Generation Studio

Generate a short **text-to-video** clip from a cinematic prompt, then replace the
generated person's face with **your own photo** — all locally, on Apple Silicon.

Portfolio project 04 (BU Generative AI final). Built **around** existing pretrained
models and open-source inference code; **no model is trained from scratch**.

> Every exported clip is labelled **AI-GENERATED · FACE-REPLACED**. Use only your
> own/consented photo and the fictional generated adult. Do not impersonate real
> people or remove provenance labels.

---

## What it does
| Stage | Engine | Output |
|-------|--------|--------|
| ① Text → video | **AnimateDiff** (motion adapter `v1-5-3`) over SD1.5 `epiCRealism`, via 🤗 diffusers on **MPS** | `runs/<job>/original.mp4` |
| ② Face replacement | **FaceFusion 3.9.2** `headless-run`, model `inswapper_128` | `runs/<job>/personalized_labeled.mp4` |
| ③ Compare + export | ffmpeg / imageio + run manifest | A/B videos, `manifest.json`, sampled frames |

### Proof (studio UI, live)
![CineMe AI Personalize tab](docs/img/ui-personalize-evidence.png)
*The studio with the user's own photo loaded, the generated clip, and the
face-replaced output labelled AI-generated.*

### Why AnimateDiff instead of Wan2.1 / LTX-Video
This machine has **16 GB unified memory**. Wan2.1-T2V-1.3B needs a ~22.7 GB
umt5-xxl text encoder (~29 GB download); LTX-Video needs a ~19 GB T5-XXL encoder.
Neither fits the memory/time budget. AnimateDiff uses a small CLIP encoder + SD1.5
backbone (~5–6 GB) and does **genuine text-to-video diffusion inference**. Full
reasoning + measured sizes: [`docs/model-provenance.md`](docs/model-provenance.md).

---

## Hardware this was built/run on
Apple **M5**, 16 GB unified memory, macOS 26.5.2, Metal 4 (PyTorch MPS), no CUDA.

## Setup

Two **isolated** environments (generation vs. face swap) to avoid dependency clashes.

```bash
# 1. Generation env (Python 3.12)
python3.12 -m venv .venv-gen
./.venv-gen/bin/pip install -U pip
./.venv-gen/bin/pip install torch torchvision "diffusers>=0.32" "transformers>=4.46" \
    accelerate safetensors huggingface_hub imageio imageio-ffmpeg opencv-python-headless gradio
```

```bash
# 2. Face-swap env — FaceFusion 3.9.2 (needs system ffmpeg+ffprobe)
brew install ffmpeg
git clone --depth 1 https://github.com/facefusion/facefusion vendor/facefusion
python3.12 -m venv .venv-face
./.venv-face/bin/pip install -U pip
./.venv-face/bin/pip install -r vendor/facefusion/requirements.txt
```

Model weights download automatically on first run (AnimateDiff ~5–6 GB to
`models/hf/`; FaceFusion models to its own cache). They are **gitignored**.

## Usage

```bash
# Generate one clip (text-to-video)
./.venv-gen/bin/python scripts/generate.py --preset campus --seed 42
```

```bash
# Replace the face with your own photo (kept local)
./.venv-gen/bin/python scripts/personalize.py --job <job_id> --source private/myface.jpg
```

```bash
# Launch the studio UI  →  http://127.0.0.1:7871
./.venv-gen/bin/python app.py
```

```bash
# Tests + evaluation report
./.venv-gen/bin/python -m pytest -q
./.venv-gen/bin/python scripts/evaluate.py
```

Presets: `campus`, `cyberpunk`, `space`, `mountain` (see `configs/presets.json`).

## Layout
```
app.py                    Gradio studio UI (port 7871)
src/        config, generation (AnimateDiff), personalization (FaceFusion), video_utils, manifest
scripts/    smoke_test, generate, personalize, evaluate
configs/    presets.json
docs/       model-provenance, environment, architecture, development-log, evaluation, limitations
presentation/  narration.md, demo-checklist.md
runs/       per-job outputs + manifest.json   (gitignored; approved samples → results/)
private/    your face photo                    (gitignored, never uploaded)
models/ vendor/ .venv-*/                        (gitignored)
```

## Privacy & safety
- Your photo stays in `private/` (gitignored) and is processed locally; never uploaded or published.
- Generated subjects are fictional adults; FaceFusion safeguards are left intact.
- Outputs carry a burned-in AI-generated / face-replaced label.

## Attribution
Upstream models, licenses, versions and adapted code:
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). This repository's original
contribution is the **application** around these models (adapters, manifest,
validation, fallback ladder, presets, UI) — not the models themselves.
