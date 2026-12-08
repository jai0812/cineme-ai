"""Central configuration and paths for CineMe AI.

Keeps model caches, runs and private inputs inside the project so this project
does not touch sibling projects or shared caches.
"""
from __future__ import annotations
import json
import os
from pathlib import Path

# ---- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = PROJECT_ROOT / "runs"
PRIVATE_DIR = PROJECT_ROOT / "private"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIGS_DIR = PROJECT_ROOT / "configs"

# Isolate the Hugging Face cache inside the project (avoid shared-cache contention).
HF_HOME = MODELS_DIR / "hf"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
# MPS: allow fallback for the few ops not yet implemented on Metal.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

for _d in (MODELS_DIR, RUNS_DIR, PRIVATE_DIR, RESULTS_DIR, HF_HOME):
    _d.mkdir(parents=True, exist_ok=True)

# ---- Model selection -------------------------------------------------------
# Text-to-video engine (chosen for 16 GB unified-memory Apple Silicon; see
# docs/model-provenance.md for why Wan2.1/LTX-Video were not viable locally).
BASE_MODEL = "emilianJR/epiCRealism"            # photorealistic SD1.5 backbone (diffusers format)
MOTION_ADAPTER = "guoyww/animatediff-motion-adapter-v1-5-3"  # AnimateDiff v3 motion module

# Face swap (FaceFusion, configured separately in its own environment).
FACE_SWAPPER_MODEL = "inswapper_128"            # default FaceFusion swap model


def get_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_presets() -> dict:
    with open(CONFIGS_DIR / "presets.json", "r", encoding="utf-8") as fh:
        return json.load(fh)
