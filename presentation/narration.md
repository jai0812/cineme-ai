# Presentation Narration — CineMe AI (3–5 min)

> Record your screen showing the actual app + a terminal. Speak to these beats.
> Numbers below are the measured ones; update if you re-run.

**0:00 — Goal & assignment**
"CineMe AI is a local-first cinematic video studio. The assignment: actually run a
free text-to-video model, then replace the generated person's face with my own
photo. Everything here runs locally on an Apple M5 with 16 GB of memory."

**0:30 — Pretrained models & attribution**
"I didn't train anything. Text-to-video is **AnimateDiff** — a published ICLR-2024
motion adapter — running over a Stable-Diffusion-1.5 photorealistic backbone through
Hugging Face diffusers. Face replacement is **FaceFusion 3.9.2** with the
`inswapper_128` model. I'll explain why I used AnimateDiff instead of Wan2.1 or
LTX-Video: those need a 19–23 GB T5 text encoder, which doesn't fit 16 GB of memory.
All of this is credited in THIRD_PARTY_NOTICES.md; my own work is the application
around these models."

**1:10 — Text prompt → original clip (show real inference)**
"Here's the 'campus' preset prompt. I run `generate.py` — this is genuine diffusion
inference on the Metal GPU." (Show terminal: 18 steps ticking.) "It produced a
16-frame, 256×256, 2-second clip in about 31 seconds. Here's the output playing —
a clear, front-facing fictional face."

**1:50 — Select my photo → face replacement**
"Now I pick my own photo — it stays on disk, never uploaded. I run FaceFusion's
official headless entry point through my adapter." (Show terminal + the personalized
clip.) "It swapped my face onto every frame in about N seconds and burned in an
'AI-GENERATED / FACE-REPLACED' label."

**2:40 — Comparison & measured results**
"Side by side: original versus personalized, same seed, same clip. The evaluation
script re-probes the real files — duration, frame count, resolution, fps, file size,
brightness — plus the measured generation and swap times. Identity resemblance is my
own subjective rating; I did not fake an objective biometric score."

**3:20 — Engineering, limitations, conclusion**
"My contribution: two decoupled adapters with explicit I/O contracts, a run-manifest
for reproducibility, a memory fallback ladder for 16 GB MPS, output validation, the
preset library, and the Gradio studio UI. Limitations: small resolution and
inswapper's 128px face region — both memory-bound. Everything is reproducible from
the README. That's CineMe AI."

---
### One-paragraph abstract (for a slide)
CineMe AI generates a short cinematic clip from a text prompt using AnimateDiff over
an SD1.5 backbone (Hugging Face diffusers, Apple MPS), then replaces the generated
person's face with the user's own photo using FaceFusion's `inswapper_128`. It adds
reproducible manifests, measured evaluation, a 16 GB memory-safe fallback, cinematic
presets, and a dark-studio Gradio UI — a complete application built around existing
pretrained models, with no training from scratch.
