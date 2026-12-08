#!/usr/bin/env python
"""CineMe AI — Personalized Cinematic Video Generation Studio (Gradio UI).

Decoupled from the model code: this UI calls the generation and personalization
adapters in `src/`. Generation runs in-process (pipeline cached); face swap runs
FaceFusion's official headless entry point in its own environment via subprocess.

Run:  ./.venv-gen/bin/python app.py      (serves http://127.0.0.1:7871)
"""
from __future__ import annotations
import json
import shutil
from pathlib import Path

import gradio as gr

from src import config, generation, personalization, manifest, video_utils

PRESETS = config.load_presets()
PORT = 7871  # unique port — avoid collision with sibling projects


# ----------------------------- backend actions -----------------------------
def do_generate(preset_key, prompt, negative, seed, steps, frames, resolution, progress=gr.Progress()):
    progress(0.02, desc="Loading pipeline / weights…")
    if preset_key and preset_key in PRESETS and not prompt.strip():
        prompt = PRESETS[preset_key]["prompt"]
        negative = PRESETS[preset_key]["negative_prompt"]

    res_map = {"384×384 (default)": 384, "320×320": 320, "256×256 (fastest)": 256}
    size = res_map.get(resolution, 384)

    job_id = manifest.new_job_id()
    job_dir = config.RUNS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    progress(0.1, desc="Generating frames on MPS…")
    out = generation.generate(
        prompt=prompt, negative_prompt=negative, seed=int(seed),
        steps=int(steps), frames=int(frames), width=size, height=size,
        out_dir=job_dir,
    )
    meta = video_utils.probe(out["original_mp4"])

    m = manifest.base_manifest(job_id)
    m.update({
        "stage": "generated", "preset": preset_key, "backend": out["backend"],
        "checkpoint_id": out["checkpoint_id"], "motion_adapter": out["motion_adapter"],
        "prompt": prompt, "negative_prompt": negative, "seed": out["seed"],
        "width": out["width"], "height": out["height"], "frame_count": meta["frame_count"],
        "fps": meta["fps"], "steps": out["steps"], "guidance_scale": out["guidance_scale"],
        "device": out["device"], "dtype": out["dtype"],
        "generation_seconds": out["generation_seconds"],
        "original_output": str(Path(out["original_mp4"]).relative_to(config.PROJECT_ROOT)),
        "original_output_metadata": meta, "warnings": out["warnings"],
    })
    manifest.save(m, job_dir / "manifest.json")

    status = (f"✅ Generated **{meta['frame_count']} frames** @ {meta['width']}×{meta['height']}, "
              f"{meta['fps']} fps ({meta['duration_seconds']}s) in **{out['generation_seconds']}s** "
              f"on `{out['device']}` ({out['dtype']}). Seed {out['seed']}.")
    if out["warnings"]:
        status += "\n\n⚠️ " + "; ".join(out["warnings"])
    return out["original_mp4"], job_id, status, json.dumps(m, indent=2)


def do_personalize(job_id, source_photo, provider, progress=gr.Progress()):
    if not job_id:
        return None, "⚠️ Generate or select a clip first.", ""
    if not source_photo:
        return None, "⚠️ Choose your own face photo (kept local, never uploaded).", ""
    job_dir = config.RUNS_DIR / job_id
    target = job_dir / "original.mp4"
    if not target.exists():
        return None, f"⚠️ No original.mp4 for job {job_id}.", ""

    progress(0.1, desc="Running FaceFusion face swap…")
    raw = job_dir / "personalized_raw.mp4"
    res = personalization.swap_face(source_photo, target, raw,
                                    execution_providers=provider)
    if not res["ok"]:
        return None, f"❌ FaceFusion failed (exit {res['exit_code']}).\n```\n{res['stderr_tail']}\n```", ""

    progress(0.85, desc="Adding provenance label…")
    final = job_dir / "personalized_labeled.mp4"
    video_utils.add_label(raw, final, "AI-GENERATED  •  FACE-REPLACED")
    meta = video_utils.probe(final)

    mpath = job_dir / "manifest.json"
    m = json.loads(mpath.read_text()) if mpath.exists() else manifest.base_manifest(job_id)
    m.update({
        "stage": "personalized", "face_swap_model": res["face_swap_model"],
        "face_swap_provider": res["face_swap_provider"], "swap_seconds": res["swap_seconds"],
        "personalized_output": str(final.relative_to(config.PROJECT_ROOT)),
        "personalized_output_metadata": meta,
        "source_consent": "user-confirmed: own photo, used locally with consent",
    })
    manifest.save(m, mpath)

    status = (f"✅ Face replaced with **{res['face_swap_model']}** ({res['face_swap_provider']}) "
              f"in **{res['swap_seconds']}s**. Output labelled AI-generated / face-replaced.")
    return str(final), status, json.dumps(m, indent=2)


def list_history():
    rows = []
    for mp in sorted(config.RUNS_DIR.glob("*/manifest.json"), reverse=True):
        try:
            m = json.loads(mp.read_text())
        except Exception:
            continue
        rows.append([m.get("job_id"), m.get("preset"), m.get("stage"),
                     f"{m.get('width')}×{m.get('height')}", m.get("seed"),
                     m.get("generation_seconds"), m.get("swap_seconds")])
    return rows


def pick_latest_job():
    mps = sorted(config.RUNS_DIR.glob("*/manifest.json"), reverse=True)
    return json.loads(mps[0].read_text()).get("job_id") if mps else ""


# ----------------------------- UI -----------------------------
CSS = """
.gradio-container {background: radial-gradient(1200px 600px at 20% -10%, #1b2440 0%, #0b0f1a 55%) !important; color:#e8ecf5;}
#title {font-size: 30px; font-weight: 800; letter-spacing:.5px;
        background: linear-gradient(90deg,#7aa2ff,#b388ff 60%,#ff8fd0); -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
#subtitle {color:#9fb0d0; margin-top:-6px;}
.panel {background: rgba(255,255,255,.04)!important; border:1px solid rgba(255,255,255,.08)!important; border-radius:16px!important;}
footer {visibility:hidden;}
"""

THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")
with gr.Blocks(title="CineMe AI") as demo:
    gr.Markdown("<div id='title'>🎬 CineMe AI</div>"
                "<div id='subtitle'>Personalized Cinematic Video Studio — real text-to-video (AnimateDiff · MPS) + FaceFusion face replacement</div>")
    cur_job = gr.State("")

    with gr.Tabs():
        with gr.Tab("① Generate"):
            with gr.Row():
                with gr.Column(scale=5, elem_classes="panel"):
                    preset = gr.Dropdown(label="Cinematic preset",
                                         choices=[(v["label"], k) for k, v in PRESETS.items()],
                                         value="campus")
                    prompt = gr.Textbox(label="Prompt (blank = use preset)", lines=3, placeholder="Leave blank to use the selected preset…")
                    negative = gr.Textbox(label="Negative prompt", lines=2,
                                          value=PRESETS["campus"]["negative_prompt"])
                    with gr.Row():
                        seed = gr.Number(label="Seed", value=42, precision=0)
                        steps = gr.Slider(10, 30, value=20, step=1, label="Steps")
                    with gr.Row():
                        frames = gr.Slider(8, 16, value=16, step=1, label="Frames (8 fps)")
                        resolution = gr.Dropdown(["384×384 (default)", "320×320", "256×256 (fastest)"],
                                                 value="384×384 (default)", label="Resolution")
                    gen_btn = gr.Button("🎥 Generate video", variant="primary")
                with gr.Column(scale=6, elem_classes="panel"):
                    orig_video = gr.Video(label="Original generated clip", autoplay=True, loop=True)
                    gen_status = gr.Markdown()
            with gr.Accordion("Run manifest (reproducible metadata)", open=False):
                gen_manifest = gr.Code(language="json")

        with gr.Tab("② Personalize"):
            gr.Markdown("Use **your own** photo. It stays on this machine — never uploaded or published.")
            with gr.Row():
                with gr.Column(scale=5, elem_classes="panel"):
                    photo = gr.Image(label="Your face photo (local)", type="filepath", sources=["upload"])
                    provider = gr.Dropdown(["cpu", "coreml"], value="cpu", label="Execution provider")
                    job_box = gr.Textbox(label="Target job id", info="Auto-filled from the last generated clip")
                    swap_btn = gr.Button("🪄 Replace face (FaceFusion)", variant="primary")
                    swap_status = gr.Markdown()
                with gr.Column(scale=6, elem_classes="panel"):
                    with gr.Row():
                        ab_orig = gr.Video(label="Original", autoplay=True, loop=True)
                        pers_video = gr.Video(label="Personalized (AI-generated · face-replaced)", autoplay=True, loop=True)
            with gr.Accordion("Run manifest", open=False):
                pers_manifest = gr.Code(language="json")

        with gr.Tab("③ History"):
            hist = gr.Dataframe(headers=["job", "preset", "stage", "resolution", "seed", "gen_s", "swap_s"],
                                datatype=["str"] * 7, interactive=False)
            refresh = gr.Button("↻ Refresh")

        with gr.Tab("ℹ️ About / Models"):
            gr.Markdown(f"""
**Text-to-video**: AnimateDiff motion adapter `{config.MOTION_ADAPTER}` over SD1.5 backbone
`{config.BASE_MODEL}` (diffusers {__import__('diffusers').__version__}, device `{config.get_device()}`, fp16).
**Face swap**: FaceFusion 3.9.2 `headless-run`, model `inswapper_128`.
Chosen over Wan2.1/LTX because their ~19–23 GB T5 text encoders exceed 16 GB unified memory.
All outputs are labelled AI-generated. See `THIRD_PARTY_NOTICES.md` and `docs/`.
""")

    # wiring
    def _after_gen(video, jid, status, mani):
        return video, jid, status, mani, jid, video
    gen_btn.click(do_generate, [preset, prompt, negative, seed, steps, frames, resolution],
                  [orig_video, cur_job, gen_status, gen_manifest]).then(
                  lambda j, v: (j, v), [cur_job, orig_video], [job_box, ab_orig])
    swap_btn.click(do_personalize, [job_box, photo, provider],
                   [pers_video, swap_status, pers_manifest])
    refresh.click(list_history, None, hist)
    demo.load(list_history, None, hist)
    demo.load(pick_latest_job, None, job_box)

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=PORT, share=False,
                        inbrowser=False, theme=THEME, css=CSS)
