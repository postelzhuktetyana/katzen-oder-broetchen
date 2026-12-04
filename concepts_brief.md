# Zero-Pre-Launch Mobile Demo of Katzen oder Brötchen (Google Cloud Run)

* **Author:** postelzhuktetyana
* **Date:** 2026-12-04

## Overview

We want to demonstrate the *Katzen oder Brötchen* two-model comparison (`Pretrained ResNet-34` vs. `Custom Scratch CNN`) on an iPad, iPhone, or Android tablet without a laptop. The demo must run live inference on uploaded or selected images, match the exact behavior of `app.py` (independent Sigmoid probabilities, 50% threshold, 4-state German verdicts, and comparison banner), require zero pre-launch steps in the presentation room, and avoid paid Hugging Face Spaces tiers or `git-lfs`.

Because the author already has a Google Cloud account, the recommended approach is deploying the existing `app.py` as a containerized **Google Cloud Run** service. This preserves 100% Python/FastAI/Gradio parity with zero model conversion, exposes a public HTTPS URL that works on iPad, iPhone, and Android browsers, and scales to zero when idle under Google Cloud Run's free tier.

## Analysis

### Why Google Cloud Run Fits the Constraints
1. **Exact Behavioral Parity (`app.py` Untouched in Logic):** Running the original FastAI `.pkl` models (`cat_or_bun_multilabel_model.pkl` at 83.43 MB and `cat_or_bun_scratch_model.pkl` at 1.55 MB) inside Python eliminates preprocessing drift, ONNX export bugs, and JavaScript UI rewrites.
2. **Zero Pre-Launch on Any Mobile Device:** Cloud Run provides a permanent HTTPS URL (`https://<service>.run.app`). Any iPad, iPhone, or Android tablet can open the URL directly in Safari or Chrome and upload photos from the camera or photo library with no terminal or notebook startup in the room.
3. **Git Hygiene Preserved:** `models/*.pkl` remain in `.gitignore` and are never committed to Git. A `.gcloudignore` file (separate from `.gitignore`) allows `gcloud run deploy` / Cloud Build to bundle the local `models/` directory into the container image while keeping the Git repository lightweight.

### Key Risks & Operational Constraints
1. **Memory & Cold-Start Latency:** CPU PyTorch + FastAI + Gradio + both `.pkl` models require at least **2 GiB RAM** (recommended: `--memory 2Gi --cpu 2`) to avoid out-of-memory crashes. With `--min-instances 0` (free tier), cold starts after idle periods take roughly **15–30 seconds** while the container boots and unpickles both models.
2. **Gradio Server Binding & Session Affinity:** `app.py` currently calls `demo.launch(theme=...)`, which defaults to `127.0.0.1:7860`. Cloud Run requires listening on `0.0.0.0` and the `PORT` environment variable (`8080` by default). Additionally, Gradio keeps UI/queue state in-process, so Cloud Run should be configured with `--max-instances 1` (or `--session-affinity`) for a single-room demo to prevent multi-instance state mismatches.
3. **Cost Caveat (Artifact Registry vs. Cloud Run Compute):** Cloud Run's compute free tier (2M requests, 360,000 GB-seconds, 180,000 vCPU-seconds/month) easily covers coursework demos when scaled to zero. However, a PyTorch + FastAI Docker image is ~2–3 GB, and Google Artifact Registry only includes 0.5 GB/month free (beyond that, storage costs roughly \$0.10/GB/month, or a few cents total if cleaned up after the demo).

## Goals vs. Non-Goals

* **In-Scope Goals:**
  * Public HTTPS Gradio demo on Google Cloud Run accessible from iPad, iPhone, and Android tablet browsers.
  * Exact `app.py` behavior: side-by-side `Pretrained ResNet-34` and `Custom Scratch CNN`, 50% threshold, 4-state German verdicts, comparison banner, and `testing_images/` examples.
  * Minimal `Dockerfile`, `.dockerignore` / `.gcloudignore`, and `PORT`/`0.0.0.0` support in `app.py` without breaking local `python app.py` execution.
  * Keeping `models/*.pkl` out of Git.
* **Out-of-Scope Non-Goals:**
  * Exporting models to ONNX, TensorFlow Lite, or building a separate JavaScript/PWA frontend.
  * Building a native Android APK with bundled Python (e.g., Chaquopy/Buildozer).
  * Multi-region scaling or production authentication.

## Alternatives Weighed

* **GitHub Pages + `onnxruntime-web` PWA:** Rejected by author in favor of Google Cloud Run — works offline via Service Worker, but requires ONNX export, JS UI rewrite, and careful FastAI-to-Canvas preprocessing parity verification.
* **Hugging Face Spaces (Gradio / Docker SDK):** Rejected by author — HF Spaces marks `Gradio` and `Docker` SDKs as `Paid`, leaving only `Static` free (documented in `sessions/session_09_summary.md`).
* **Render / PythonAnywhere / Railway / Fly.io Free Tiers:** Rejected — Render's 512 MB RAM OOMs on PyTorch + FastAI, PythonAnywhere's free tier lacks Gradio/WebSocket support, and Railway/Fly.io are not permanently free.
* **Streamlit Community Cloud:** Rejected — ~1 GB RAM limit is tight for PyTorch + FastAI + ResNet-34 and would require rewriting `app.py` from Gradio to Streamlit.
* **Google Colab (`share=True`):** Rejected by author — requires running notebook cells before presenting, violating the zero-pre-launch constraint.
* **Android APK with Bundled Python (Chaquopy / Buildozer):** Rejected — FastAI + PyTorch dependencies fail or bloat APKs to 500 MB–1.5 GB+, and `.apk` locks out iPad and iPhone.

## Key Decisions & Staging for Next Steps

1. **Deployment Target:** Google Cloud Run (`--memory 2Gi`, `--cpu 2`, `--min-instances 0`, `--max-instances 1`, `--allow-unauthenticated`).
2. **Code & Container Changes:** Update `app.py` to read `PORT` and bind `0.0.0.0` when `PORT` is set (keeping local `python app.py` unchanged), add a CPU-only PyTorch `Dockerfile`, and configure `.dockerignore`/`.gcloudignore` so `models/*.pkl` and `testing_images/` are included in the container build without tracking `.pkl` in Git.
3. **Verification:** Build and test the container locally (if Docker is available) or deploy to Cloud Run, verify cold-start latency and memory usage, and test photo upload + `Beispielbilder` from an iPad/iPhone/Android browser.
