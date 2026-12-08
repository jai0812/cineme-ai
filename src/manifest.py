"""Run-manifest schema + helpers. Unknown values are null, never invented."""
from __future__ import annotations
import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path


def new_job_id() -> str:
    return "job_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def base_manifest(job_id: str) -> dict:
    """Manifest skeleton following PROJECT.md schema; fields filled as stages run."""
    return {
        "job_id": job_id,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "stage": "init",
        "backend": None,
        "checkpoint_id": None,
        "checkpoint_revision": None,
        "motion_adapter": None,
        "prompt": None,
        "negative_prompt": None,
        "preset": None,
        "seed": None,
        "width": None,
        "height": None,
        "frame_count": None,
        "fps": None,
        "steps": None,
        "guidance_scale": None,
        "device": None,
        "dtype": None,
        "generation_seconds": None,
        "original_output": None,
        "original_output_metadata": None,
        "face_swap_model": None,
        "face_swap_provider": None,
        "swap_seconds": None,
        "personalized_output": None,
        "personalized_output_metadata": None,
        "source_consent": None,  # e.g. "user-confirmed own photo"; never biometric detail
        "warnings": [],
        "license_references": {
            "base_model": "emilianJR/epiCRealism (SD1.5 fine-tune) — CreativeML OpenRAIL-M",
            "motion_adapter": "guoyww/animatediff-motion-adapter-v1-5-3 — Apache-2.0",
            "face_swapper": "FaceFusion — OpenRAIL-AS; see THIRD_PARTY_NOTICES.md",
        },
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "generation_route": "local",  # vs "hosted"
        "evaluation": None,
    }


def save(manifest: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest["updated_at"] = now_iso()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return path
