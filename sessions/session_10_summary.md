# Session 10 Summary: Mobile Demo Brainstorm & Google Cloud Run Deployment Setup

**Date**: December 4, 2026  
**Project**: *Katzen oder Brötchen* (Coursework Image Classifier)  
**Files Touched**: [`app.py`](../app.py), [`Dockerfile`](../Dockerfile), [`requirements-app.txt`](../requirements-app.txt), [`.gcloudignore`](../.gcloudignore), [`concepts_brief.md`](../concepts_brief.md), [`sessions/session_10_summary.md`](session_10_summary.md)

---

## 1. Key Outcomes & Architectural Decisions

1. **Brainstormed Laptop-Free Mobile Demo Alternatives ([`concepts_brief.md`](../concepts_brief.md))**:
   - Constraints established: live inference on uploaded/selected images, iPad/iPhone/Android tablet in the presentation room (internet available), zero pre-launch steps in the room, minimal/free cost, and exact parity with [`app.py`](../app.py).
   - Evaluated and rejected:
     - **Render / PythonAnywhere / Railway / Fly.io free tiers**: 512 MB RAM OOMs on PyTorch + FastAI, lacks Gradio WebSocket support, or is not permanently free.
     - **Streamlit Community Cloud**: ~1 GB RAM is tight for ResNet-34 + FastAI and requires rewriting [`app.py`](../app.py).
     - **Android APK with bundled Python (Chaquopy / Buildozer)**: FastAI dependencies cross-compile poorly or bloat APKs to 500 MB–1.5 GB+, and `.apk` excludes iPad/iPhone.
     - **GitHub Pages + `onnxruntime-web` PWA**: Viable offline option, but requires ONNX export, JS UI rewrite, and preprocessing parity verification; author chose **Google Cloud Run** instead since a Google Cloud account is already available.
2. **Prepared Google Cloud Run Containerization**:
   - Updated [`app.py`](../app.py) to read `PORT` from the environment and bind `0.0.0.0` when `PORT` is set, while keeping local `python app.py` behavior unchanged.
   - Added [`requirements-app.txt`](../requirements-app.txt) excluding notebook/scraping dependencies (`bing-image-downloader`, `duckduckgo_search`, `ipywidgets`, `matplotlib`).
   - Added [`Dockerfile`](../Dockerfile) (`python:3.13-slim`, `libgomp1`, CPU-only PyTorch wheels from `download.pytorch.org/whl/cpu` installed before `fastai` to avoid ~2.5 GB of unused CUDA libraries).
   - Added [`.gcloudignore`](../.gcloudignore) so `gcloud run deploy --source .` includes `models/*.pkl` and `testing_images/` in the Cloud Build context while `models/*.pkl` stay untracked in Git.

---

## 2. Challenges & Errors Encountered (and Resolutions)

| # | Challenge / Error | Root Cause | Resolution |
|---|---|---|---|
| 1 | Most free Python PaaS tiers cannot run [`app.py`](../app.py) | PyTorch + FastAI + Gradio + 84 MB ResNet-34 exceeds 512 MB RAM limits (e.g., Render) or lacks WebSocket support (PythonAnywhere). | Selected Google Cloud Run (`--memory 2Gi --cpu 2 --min-instances 0`), which fits coursework demo compute within the free tier. |
| 2 | Default `pip install torch` on Linux bloats Docker images | PyPI `torch` bundles ~2.5 GB of NVIDIA CUDA libraries unused on CPU-only Cloud Run. | Configured [`Dockerfile`](../Dockerfile) to install `torch` and `torchvision` from `https://download.pytorch.org/whl/cpu` first, plus a slim [`requirements-app.txt`](../requirements-app.txt). |
| 3 | `.gitignore` blocks `models/*.pkl` from `gcloud` source uploads | `gcloud` falls back to `.gitignore` when `.gcloudignore` is absent, which would omit the `.pkl` models from the container build. | Added explicit [`.gcloudignore`](../.gcloudignore) ignoring `.git/`, `.venv/`, `data/`, and notebooks while allowing `models/*.pkl` and `testing_images/`. |
| 4 | Gradio binds `127.0.0.1:7860` by default | Cloud Run requires listening on `0.0.0.0:$PORT` (default `8080`) and keeping single-instance state for Gradio. | Updated [`app.py`](../app.py) to bind `0.0.0.0` and `int(PORT)` when `PORT` is set, and specified `--max-instances 1` in the Cloud Run deploy command. |
| 5 | `docker` and `gcloud` CLIs are not installed in this Linux workspace | Deployment tools are not present in the local container/sandbox environment. | Verified [`app.py`](../app.py) syntax with `python3 -m py_compile app.py`; Cloud Run deployment must be executed from a machine with `gcloud` CLI (or Google Cloud Shell). |
| 6 | Cloud Run returned `Service Unavailable` (503) on first deploy (`TypeError: get_logger() takes 1 positional argument...` in `fastapi/telemetry/_asgi.py`) | `gradio` pulled FastAPI `>=0.142.0` (which added native OpenTelemetry `_native_telemetry` in `fastapi/telemetry/_asgi.py`) with an incompatible `opentelemetry-api` signature, crashing Gradio's `/gradio_api/startup-events` self-check. | Pinned `fastapi>=0.115.2,<0.142.0` in [`requirements-app.txt`](../requirements-app.txt) to avoid the broken native telemetry hook. |

---

## 3. Current Repository & Verification State

- **Files Created / Modified**:
  - [`app.py`](../app.py): Added `os` import and conditional `0.0.0.0:$PORT` launch parameters.
  - [`Dockerfile`](../Dockerfile): Created CPU-only Python 3.13 container definition copying `app.py`, `models/*.pkl`, and `testing_images/`.
  - [`requirements-app.txt`](../requirements-app.txt): Created slim runtime dependency list for the demo container.
  - [`.gcloudignore`](../.gcloudignore): Created explicit Cloud Build ignore rules.
  - [`concepts_brief.md`](../concepts_brief.md): Documented brainstorm analysis and rejected alternatives.
  - [`sessions/session_10_summary.md`](session_10_summary.md): This session summary.
- **Verified**:
  - `python3 -m py_compile app.py` passed (exit code 0) with `/usr/bin/python3`.
  - Confirmed `models/cat_or_bun_multilabel_model.pkl` (84 MB) and `models/cat_or_bun_scratch_model.pkl` (1.6 MB) exist locally.
  - User deployed to Google Cloud Run (`europe-west1`, `https://katzen-oder-broetchen-131610660272.europe-west1.run.app`), resolved the initial FastAPI `0.142+` telemetry 503 via `fastapi>=0.115.2,<0.142.0`, and confirmed the live URL works.

---

## 4. Next Steps / Open Issues

1. **Tuesday Demo Pre-Warm**:
   - Because Cloud Run is configured with `--min-instances 0`, it scales to zero automatically (~15 minutes after the last request) and uses 0 CPU/RAM while idle.
   - Open `https://katzen-oder-broetchen-131610660272.europe-west1.run.app` once on the iPad/tablet 1–2 minutes before presenting so the container completes its ~15–30s cold start ahead of the live demo.
2. **Post-Demo Cleanup** (run after Tuesday's presentation to stop Artifact Registry storage charges beyond the 0.5 GB free tier):
   ```bash
   gcloud run services delete katzen-oder-broetchen --region europe-west1
   gcloud artifacts repositories delete cloud-run-source-deploy --location europe-west1
   ```
   *(Or delete the Cloud Run service and Artifact Registry repository in the Google Cloud Console.)*
