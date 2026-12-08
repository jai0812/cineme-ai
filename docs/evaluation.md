# Evaluation

All numbers are **measured** from the actual output files via
`scripts/evaluate.py` (which re-probes the MP4s) and the run manifests. No value is
fabricated; unknowns are `null`.

## Baseline (same clip, before vs after)
Original generated clip vs. personalized (face-replaced) clip — identical seed,
prompt and source video, so the only change is the face.

## Evidence screenshot (studio UI, Personalize tab)
![CineMe AI — Personalize tab: user's own photo (left) and the AI-generated,
face-replaced result with its burned-in label (right)](img/ui-personalize-evidence.png)

The CineMe AI studio running live: the user's own photo loaded locally (left), the
original generated clip (centre), and the personalized output on the right carrying
the "AI-GENERATED · FACE-REPLACED" provenance label. Full-size copy in
`results/approved-samples/ui-personalize-evidence.png`.

## Quantitative (run `scripts/evaluate.py` for the live table)

### Generation — job `job_20261207_202733_a5cdb6` (campus, seed 42)
| Metric | Value |
|--------|-------|
| Backend | AnimateDiff (diffusers 0.43.0) |
| Checkpoint / adapter | `emilianJR/epiCRealism` / `animatediff-motion-adapter-v1-5-3` |
| Device / dtype | MPS / float16 |
| Resolution · frames · fps | 256×256 · 16 · 8 (= 2.0 s) |
| Steps · guidance | 18 · 7.5 |
| **Generation wall-clock** | **31.24 s** |
| Output size | ~81 KB |
| Mean brightness (black-frame guard) | 83.3 (healthy) |

### Personalization — same job, user's own photo (consent confirmed)
| Metric | Value |
|--------|-------|
| Face-swap model / provider | `inswapper_128` / cpu (onnxruntime 1.31.0) |
| **Swap wall-clock** | **18.44 s** (16 frames) |
| Personalized resolution · frames · fps | 256×256 · 16 · 8 (= 2.0 s) — preserved |
| Output size | ~48.9 KB |
| Mean brightness | 80.23 (vs 83.32 original — consistent) |
| Face changed (mean abs pixel diff, middle frame) | 8.46 (swap applied, not a copy) |

_(Before the real photo, a FaceFusion pipeline smoke test with a throwaway face
confirmed the swap runs end-to-end; that test output was deleted.)_

## Qualitative (subjective — labelled as such)
- **Prompt adherence**: front-facing adult face on a campus-like background — matches preset intent.
- **Identity resemblance** (self-rated, subjective — _not_ an objective biometric score): _tbd_.
- **Temporal consistency**: some flicker over 16 frames (expected for SD1.5 motion).
- **Blending artifacts** (inspect first/middle/last frames in `frames_personalized/`): _tbd_.

## Method notes
- Frame inspection: first/middle/last PNGs saved per stage under `runs/<job>/frames_*`.
- We did **not** add a face-recognition model to manufacture an identity score
  (the brief warns against this). Resemblance is a human judgement.
- Second seed/preset grids are optional stretch work (not run by default).
