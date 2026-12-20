---
title: Overwatch Drone Security Analyst
emoji: 🚁
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---
# Overwatch: drone security analyst

An agent that watches a property through one docked drone, remembers what it saw and what it did not look at, and raises alerts.

Run: `uv venv && uv pip install -r requirements.txt pytest && .venv/bin/uvicorn app.server:app --port 8765`
Test: `.venv/bin/python -m pytest tests`   Evaluate: `.venv/bin/python experiments/evaluate.py`

Optional: set `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` (any OpenAI-compatible endpoint) to have answers phrased by a model. Without them the app is fully functional and needs no keys.

`perception/` is the offline video stage: detection and registration, scene building, captions.

Footage: MEVA UAV drop 01, Kitware Inc. / IARPA, https://mevadata.org, CC BY 4.0, resized and annotated. The detector weights (EdgeFirst VisDrone YOLO11m) are AGPL-3.0 and are not shipped here.
