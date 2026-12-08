# Deployment (optional — after the academic deadline)

Local-first by design; no deployment is required for the assignment. If you later
want a shareable artifact:

## Local run (recommended)
```bash
./.venv-gen/bin/python app.py   # http://127.0.0.1:7871
```
No public Gradio share tunnel is used (`share=False`).

## Static project website (optional)
A static page may embed the **approved** original + personalized MP4s with clear AI
labels, the architecture diagram, measured results, and a repo link. Before any
publish:
- Confirm model/checkpoint licenses permit redistribution of outputs.
- Never publish the raw face photo, private logs, restricted weights, or an inference API.
- Keep the AI-generated / face-replaced labels on all clips.
- Get explicit user approval before any GitHub push or deploy.

## Notes
- Hosting the model itself would need a GPU host; out of scope and not free-guaranteed.
- The generation backend is behind an adapter boundary, so a hosted Wan2.1/LTX
  backend could be swapped in later without touching the UI or personalization code.
