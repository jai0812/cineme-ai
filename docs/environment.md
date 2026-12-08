# Environment

Two **isolated** Python 3.12 virtual environments keep the diffusion stack and the
FaceFusion/ONNX stack from clashing (different pinned numpy / gradio / opencv).

| Env | Purpose | Python | Key pins |
|-----|---------|--------|----------|
| `.venv-gen` | text-to-video (diffusers/torch) + UI | 3.12.16 | torch 2.15.0, diffusers 0.43.0, transformers 5.27.0, accelerate 1.16.0, gradio 6.33.0, imageio 2.38.2, imageio-ffmpeg 0.8.2 |
| `.venv-face` | FaceFusion 3.9.2 face swap | 3.12.16 | onnxruntime 1.31.0, onnx 1.23.2, numpy 2.5.4, opencv-python-headless 5.0.0.93, scipy 1.18.1, gradio 5.50.0 |

Full pins: [`requirements-gen.txt`](../requirements-gen.txt),
[`requirements-face.txt`](../requirements-face.txt).

## System
- Apple **M5**, 16 GB unified memory, macOS 26.5.2 (Darwin 25.5.0), arm64, Metal 4.
- PyTorch device: **MPS** (`torch.backends.mps.is_available() == True`), no CUDA.
- **FFmpeg 9.1** (Homebrew) — required by FaceFusion for frame extract/merge + ffprobe
  metadata. `imageio-ffmpeg` also bundles an ffmpeg binary used by the generation side.

## Env vars (set in `src/config.py`)
- `HF_HOME = models/hf` — isolates model downloads inside the project (no shared-cache contention).
- `PYTORCH_ENABLE_MPS_FALLBACK=1` — CPU fallback for ops not yet on Metal.

## Recreate
```bash
python3.12 -m venv .venv-gen && ./.venv-gen/bin/pip install -U pip && \
  ./.venv-gen/bin/pip install -r requirements-gen.txt
python3.12 -m venv .venv-face && ./.venv-face/bin/pip install -U pip && \
  ./.venv-face/bin/pip install -r requirements-face.txt
brew install ffmpeg
git clone --depth 1 https://github.com/facefusion/facefusion vendor/facefusion
```
Weights are downloaded on first run and are **not** committed (`.gitignore`).
