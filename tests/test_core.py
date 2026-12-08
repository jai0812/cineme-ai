"""Unit tests (no heavy model inference): manifest schema, paths, validation, metadata.

Integration generation/swap are exercised by scripts/smoke_test.py and the real
runs in runs/ (see docs/evaluation.md). These are clearly separated from mocks.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import manifest, video_utils, config  # noqa: E402


# ---- manifest schema -------------------------------------------------------
REQUIRED_KEYS = {
    "job_id", "created_at", "stage", "backend", "checkpoint_id", "prompt", "seed",
    "width", "height", "frame_count", "fps", "steps", "device", "generation_seconds",
    "original_output", "face_swap_model", "swap_seconds", "personalized_output",
    "source_consent", "warnings", "license_references",
}


def test_manifest_has_required_keys():
    m = manifest.base_manifest("job_test")
    assert REQUIRED_KEYS.issubset(m.keys())


def test_manifest_unknowns_are_null_not_fabricated():
    m = manifest.base_manifest("job_test")
    # Unknown numeric fields must be None, never invented numbers.
    for k in ("generation_seconds", "swap_seconds", "frame_count", "fps"):
        assert m[k] is None


def test_unique_job_ids():
    ids = {manifest.new_job_id() for _ in range(50)}
    assert len(ids) == 50


def test_manifest_roundtrip(tmp_path):
    m = manifest.base_manifest("job_rt")
    m["seed"] = 123
    p = manifest.save(m, tmp_path / "manifest.json")
    loaded = json.loads(Path(p).read_text())
    assert loaded["seed"] == 123
    assert loaded["job_id"] == "job_rt"


# ---- video utils -----------------------------------------------------------
def test_write_probe_sample_roundtrip(tmp_path):
    frames = [(np.random.rand(64, 64, 3) * 255).astype("uint8") for _ in range(8)]
    mp4 = video_utils.write_video(frames, tmp_path / "v.mp4", fps=8)
    assert mp4.exists() and mp4.stat().st_size > 0
    meta = video_utils.probe(mp4)
    assert meta["frame_count"] == 8
    assert meta["width"] == 64 and meta["height"] == 64
    assert meta["duration_seconds"] is not None
    sampled = video_utils.sample_frames(mp4, tmp_path / "frames")
    assert set(sampled) == {"first", "middle", "last"}
    for p in sampled.values():
        assert Path(p).exists()


def test_brightness_detects_black(tmp_path):
    black = [np.zeros((48, 48, 3), dtype="uint8") for _ in range(6)]
    mp4 = video_utils.write_video(black, tmp_path / "b.mp4", fps=8)
    assert video_utils.mean_brightness(mp4) < 5.0


def test_probe_missing_file_raises(tmp_path):
    with pytest.raises(Exception):
        video_utils.probe(tmp_path / "nope.mp4")


# ---- config / presets ------------------------------------------------------
def test_presets_valid():
    presets = config.load_presets()
    assert {"campus", "cyberpunk", "space", "mountain"}.issubset(presets)
    for key, p in presets.items():
        assert p["prompt"].strip()
        assert "negative_prompt" in p


def test_device_is_known():
    assert config.get_device() in {"mps", "cuda", "cpu"}
