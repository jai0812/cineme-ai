# Third-Party Notices — CineMe AI

CineMe AI is an application built **around** existing pretrained models and
open-source inference code. No model was trained from scratch. This file records
the upstream projects, model checkpoints, licenses, revisions and the exact code
we adapted. Public availability does not imply permission to redistribute; large
weights and third-party source are **not** committed to this repository (see
`.gitignore`). Install them from the sources below.

---

## 1. Text-to-video generation

### diffusers (inference library)
- Project: Hugging Face `diffusers`
- Version used: **0.43.0** · Repo: https://github.com/huggingface/diffusers
- License: **Apache-2.0**
- Use: we call `AnimateDiffPipeline`, `MotionAdapter`, `DDIMScheduler` and
  `diffusers.utils.export_to_video`. We did not modify library source.

### AnimateDiff motion adapter
- Model: **`guoyww/animatediff-motion-adapter-v1-5-3`**
  (https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-3)
- Paper: Guo et al., *AnimateDiff: Animate Your Personalized Text-to-Image
  Diffusion Models Without Specific Tuning*, ICLR 2024. arXiv:2307.04725.
- License: **Apache-2.0**
- Use: motion module that turns an SD1.5 text-to-image backbone into a
  text-to-**video** generator. Loaded unmodified via `MotionAdapter.from_pretrained`.

### SD1.5 photorealistic backbone
- Model: **`emilianJR/epiCRealism`** (Stable Diffusion v1.5 fine-tune, diffusers format)
  (https://huggingface.co/emilianJR/epiCRealism)
- Base lineage: Stable Diffusion v1.5 (Rombach et al., *High-Resolution Image
  Synthesis with Latent Diffusion Models*, CVPR 2022).
- License: **CreativeML OpenRAIL-M** (use-based restrictions apply; no unlawful,
  harmful, or deceptive use).
- Use: provides the UNet / VAE / CLIP text encoder that AnimateDiff animates.
  Loaded unmodified via `AnimateDiffPipeline.from_pretrained`.

### Why not Wan2.1 / LTX-Video (the originally suggested engines)
See `docs/model-provenance.md`. Both require a ~19–23 GB T5/umt5-xxl text encoder
(~28–29 GB download; ~11 GB resident even in bf16), which does not fit this
machine's **16 GB unified memory** within the assignment's time budget. AnimateDiff
uses a small CLIP text encoder and an SD1.5 backbone (~5–6 GB total) and performs
genuine text-to-video diffusion inference on Apple MPS. The suggested repositories
are credited here as the intended engines:
- Wan2.1 — https://github.com/Wan-Video/Wan2.1 · model `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (Apache-2.0 code).
- LTX-Video — https://github.com/Lightricks/LTX-Video · `Lightricks/LTX-Video`.

---

## 2. Face personalization

### FaceFusion (face-swap inference)
- Project: **FaceFusion** — https://github.com/facefusion/facefusion
- Version used: **3.9.2** · Commit: `decc6c9d8f8e014878624452c6e8fe208726b4ec`
- License: **OpenRAIL-AS** (`vendor/facefusion/LICENSE.md`; © 2026 Henry Ruhs).
  Use-based restrictions apply (no illegal, harmful, deceptive, or non-consensual use).
- Entry point reused (unmodified): `python facefusion.py headless-run
  --source-paths … --target-path … --output-path … --processors face_swapper
  --face-swapper-model inswapper_128 --execution-providers …`.
- Our code (`src/personalization.py`) only constructs a safe argument list and runs
  this official entry point as a subprocess; we do not modify FaceFusion source and
  we do not disable any safeguard.

### Swap model + auxiliary face models
- Default swap model: **`inswapper_128`** (InsightFace), downloaded automatically by
  FaceFusion from its official assets host on first `headless-run`.
- FaceFusion also downloads its own face detector / landmarker / recognizer models.
  Individual model weights may carry their own terms; see FaceFusion's model cards.
  Underlying research: InsightFace (Deng et al., *ArcFace*, CVPR 2019) and the
  `inswapper` face-swap model.

---

## 3. Supporting tools
| Tool | Version | License | Use |
|------|---------|---------|-----|
| PyTorch | 2.15.0 | BSD-3-Clause | tensor / MPS backend |
| transformers | 5.27.0 | Apache-2.0 | CLIP text encoder loading |
| accelerate | 1.16.0 | Apache-2.0 | device placement |
| safetensors | 0.8.0 | Apache-2.0 | weight loading |
| imageio / imageio-ffmpeg | 2.38.2 / 0.8.2 | BSD-2 / BSD-2 | frame I/O (bundles an ffmpeg binary) |
| FFmpeg | 9.1 (Homebrew) | LGPL/GPL | video encode + metadata (FaceFusion dependency) |
| onnxruntime | 1.31.0 | MIT | FaceFusion model execution |
| Gradio | 6.33.0 (UI) / 5.50.0 (FaceFusion) | Apache-2.0 | application UI |
| numpy / scipy / opencv-python-headless | see env files | BSD / Apache | array / vision utils |

---

## Our original contribution
The CineMe AI **application** is our own work: the generation and personalization
adapters with explicit I/O contracts (`src/`), the fallback resolution ladder for
16 GB MPS, the run-manifest schema and reproducibility layer, output validation
(brightness / decode / frame sampling), the provenance labelling, the cinematic
preset library, and the Gradio studio UI. We claim no authorship of the upstream
models or inference libraries listed above.
