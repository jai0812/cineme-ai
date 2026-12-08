# Limitations & Honest Notes

## Model / quality
- **Resolution is small (256×256, 16 frames, 2 s).** On 16 GB unified memory, fp32
  at 512² tried to allocate a single 16 GiB attention buffer (MPS OOM). We use fp16
  and a 256² default with an automatic fallback ladder. Faces are visible but not
  high-resolution; this is a memory constraint, not a quality choice.
- **AnimateDiff ≠ Wan2.1/LTX-Video.** We did not run the originally suggested engines:
  their T5/umt5-xxl text encoders (~19–23 GB) do not fit this machine in the time
  budget (see `docs/model-provenance.md`). AnimateDiff is a genuine, published
  text-to-video model and satisfies the "actually run a free text-to-video model"
  requirement, but it is a different architecture.
- **Temporal coherence** over 16 frames is limited; some flicker and minor identity
  drift are expected with SD1.5-based motion.

## Face swap
- `inswapper_128` operates at 128×128 on the face region; on a 256² video the swapped
  face is low-resolution. No face-enhancer/upscaler was run (optional, untested here —
  not presented as implemented).
- Swap quality depends on the source photo: a clear, front-facing, well-lit face with
  no occlusion works best. Profile/occluded frames may detect poorly.

## Evaluation honesty
- Timings, durations, frame counts, resolutions, file sizes and brightness are **measured**
  from the actual files (`scripts/evaluate.py` re-probes outputs).
- Identity resemblance is a **subjective self-rating**, explicitly labelled as such. We
  did **not** add a biometric recognition model to manufacture an "identity score".
- Unknown manifest fields are `null`, never invented.

## Scope not done (would be stretch work)
- Higher resolution / longer clips (needs more VRAM or a hosted GPU).
- Face enhancement, storyboard export, second-seed grids, public deployment/website.
- Wan2.1/LTX on a hosted GPU (possible follow-up; the adapter boundary makes swapping
  the generation backend straightforward).

## Reproducibility caveats
- MPS results are not bit-exact across runs even with a fixed seed.
- First run downloads ~5–6 GB of weights; subsequent runs use the local cache.
