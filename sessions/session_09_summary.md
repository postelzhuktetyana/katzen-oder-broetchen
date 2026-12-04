# Session 9 Summary: Hugging Face Spaces Evaluation & Revert to Local App

**Date**: December 4, 2026  
**Project**: *Katzen oder Brötchen* (Coursework Image Classifier)  
**Files Touched**: [`sessions/session_09_summary.md`](session_09_summary.md) (all experimental HF/ONNX files reverted)

---

## 1. Key Outcomes & Architectural Decisions

1. **Evaluated Hugging Face Spaces & Client-Side ONNX Deployment**:
   - Investigated deploying [`app.py`](../app.py) to Hugging Face Spaces, but HF Spaces gated `Gradio` and `Docker` SDKs behind a `Paid` badge, leaving only `Static` free.
   - Prototyped an alternative client-side ONNX export (`export_onnx.py` + `static_demo/` using `onnxruntime-web`) for an iPad-only presentation without a laptop.
   - **Decision**: Reverted all Hugging Face / ONNX deployment additions (`export_onnx.py`, `static_demo/`, and the `.gitignore` `*.onnx` rule) because the HF Spaces / Git LFS / Static ONNX workflow added unnecessary complexity. Returned the repository cleanly to the Session 8 local [`app.py`](../app.py) state.

---

## 2. Challenges & Errors Encountered (and Resolutions)

| # | Challenge / Error | Root Cause | Resolution |
|---|---|---|---|
| 1 | Hugging Face Spaces marks `Gradio` and `Docker` SDKs as `Paid`, leaving only `Static` free | Platform/account tier restriction on HF Spaces for Python/containerized Spaces. | Attempted a client-side ONNX `Static` workaround, then decided against the extra deployment complexity. |
| 2 | HF Spaces `git clone` / `git push` requires `git-lfs` for large model binaries (`>10 MB`) | `git-lfs` is not installed locally and `.gitignore` excludes large binaries from the coursework repo. | Reverted all HF Spaces / ONNX artifacts (`static_demo/`, `export_onnx.py`, `.gitignore` change) to keep the repository simple and focused on the working local Gradio app. |

---

## 3. Current Repository & Verification State

- **Files Created / Modified**:
  - [`sessions/session_09_summary.md`](session_09_summary.md) (this summary).
- **Reverted**:
  - Removed `static_demo/` (including generated `.onnx` models) and `export_onnx.py`.
  - Restored [`.gitignore`](../.gitignore) via `git checkout -- .gitignore`.
  - Verified [`app.py`](../app.py) matches the Session 8 local state (`demo.launch(theme=gr.themes.Default(primary_hue="purple"))`).

---

## 4. Next Steps / Open Issues (Session 10 Handoff)

1. **Brainstorm App Demo Strategy (Session 10)**:
   - Problem statement: We need a reliable, simple way to demonstrate the app on an **iPad without using a laptop**, without paying for Hugging Face Spaces (`Gradio`/`Docker` marked `Paid`) and without complex `git-lfs` / client-side ONNX workflows.
   - Explore simpler alternatives in Session 10 (e.g., pre-recorded interactive video/screen-capture + static slides, Google Colab notebook with `share=True` run from iPad browser, free Python hosting options, or lightweight single-file deployment).
2. **Coursework Report & Presentation**:
   - Reference [`DESIGN.md`](../DESIGN.md) and `sessions/session_01_summary.md`–`session_09_summary.md` (including the HF Spaces deployment constraints and trade-offs documented here).
