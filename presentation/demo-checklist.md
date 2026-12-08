# Demo & Submission Checklist

## Before recording
- [ ] `./.venv-gen/bin/python -m pytest tests/` → 9 passed
- [ ] A real original clip exists: `runs/<job>/original.mp4` (+ manifest.json)
- [ ] A personalized clip exists: `runs/<job>/personalized_labeled.mp4`
- [ ] `./.venv-gen/bin/python scripts/evaluate.py` prints real metrics
- [ ] UI launches: `./.venv-gen/bin/python app.py` → http://127.0.0.1:7871
- [ ] Your face photo is in `private/` (gitignored) — confirm it's not committed

## Record (screen capture, 3–5 min) — follow presentation/narration.md
- [ ] 0:00 state the goal/assignment
- [ ] 0:30 name the models + attribution (why AnimateDiff, not Wan/LTX)
- [ ] 1:10 run generate.py live (show steps ticking) → play original clip
- [ ] 1:50 pick your photo → run personalize → play personalized clip
- [ ] 2:40 show original vs personalized + evaluate.py numbers
- [ ] 3:20 code tour (src/ adapters), limitations, conclusion
- [ ] Show the AI-generated label is visible on the final clip

## Submit
- [ ] Source code (this repo; weights/photos excluded by .gitignore)
- [ ] README.md + THIRD_PARTY_NOTICES.md + docs/
- [ ] Recorded video (you record & upload per course instructions)
- [ ] Before/after sample clips (copy approved ones to results/approved-samples/)

## Do NOT
- [ ] Upload or publish your raw face photo
- [ ] Remove the AI-generated / face-replaced label
- [ ] Claim the upstream models as your own work
- [ ] Present untested features (face enhancer, deployment) as implemented

## Reserve the last 15–20 min before 21:30 ET for uploading everything.
