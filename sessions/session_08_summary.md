# Session 8 Summary: Local-First German Gradio App (`app.py`)

**Date**: December 4, 2026  
**Project**: *Katzen oder Brötchen* (Coursework Image Classifier)  
**Files Touched**: [`app.py`](../app.py), [`requirements.txt`](../requirements.txt), [`README.md`](../README.md)

---

## 1. Key Outcomes & Architectural Decisions

1. **Brainstorm & Design Alignment (`/egm-brainstorm`)**:
   - Evaluated the 2021 Tanishq Abraham Gradio + FastAI tutorial against our dual-model `MultiCategoryBlock` setup and modern Gradio (`gradio 6.33.0`).
   - Rejected the article's deprecated `gr.inputs` / `gr.outputs` APIs and single-model Softmax `gr.Label` framing, since our models output independent Sigmoid probabilities (`Katze`, `Brötchen`) with 4 possible states (`Katze`, `Brötchen`, `Beides (Katze & Brötchen)`, `Keines von beiden`) at a `50%` threshold.
   - Scoped Session 8 to a minimal, single-file `app.py` with German-only UI labels (deferring localization/i18n and Hugging Face Spaces deployment to keep iteration fast, while keeping `app.py` + `requirements.txt` + relative paths directly portable for Session 9).

2. **Local-First Dual-Model Gradio App ([`app.py`](../app.py))**:
   - Implemented `gr.Blocks` UI with German-only labels (`"Bild hochladen"`, `"Analysieren"`, `"Zurücksetzen"`, `"Beispielbilder"`, `"Ergebnis (50 %-Schwelle)"`, `"Unabhängige Sigmoid-Wahrscheinlichkeiten"`).
   - Loads both `models/cat_or_bun_multilabel_model.pkl` (`Pretrained ResNet-34`, 83.43 MB) and `models/cat_or_bun_scratch_model.pkl` (`Custom Scratch CNN`, 1.55 MB) onto CPU (`cpu=True`) via FastAI `load_learner()`.
   - Runs inference on both models simultaneously for every uploaded or example image (`testing_images/katzebroetchen.jpg`, `testing_images/bike.png`, `testing_images/wurst.png`) and prints an agreement/disagreement summary line above the two side-by-side cards.

3. **Documentation & Dependency Sync**:
   - Added `gradio>=4.0.0` to [`requirements.txt`](../requirements.txt) and installed `gradio 6.33.0` in the `mamba` `katzen` environment.
   - Updated [`README.md`](../README.md) (in Ukrainian) to document `app.py` in the project structure and add local Gradio launch instructions.

---

## 2. Challenges & Errors Encountered (and Resolutions)

| # | Challenge / Error | Root Cause | Resolution |
|---|---|---|---|
| 1 | 2021 reference article (`tanishq.ai`) uses `gr.inputs` / `gr.outputs` and single-model Softmax `gr.Label` | Gradio 4+/6+ removed `gr.inputs`/`gr.outputs`; single-model Softmax assumes mutually exclusive classes and cannot show side-by-side ResNet-34 vs. Scratch CNN predictions. | Built [`app.py`](../app.py) with modern `gr.Blocks`, 2 side-by-side `gr.Column` cards, explicit 4-state German verdict formatting (`50%` threshold), and native `gr.Label` independent Sigmoid bars. |
| 2 | `load_learner()` unpickling fails when `app.py` is imported as a module (`gradio app.py` / HF Spaces ASGI) | Both `.pkl` files reference `get_multi_labels` under `__main__`; when `app.py` is imported rather than run as `__main__`, pickle cannot resolve `__main__.get_multi_labels`. | Defined `get_multi_labels(img_path)` and explicitly registered `sys.modules["__main__"].get_multi_labels = get_multi_labels` before `load_learner()`. Verified via `import app`. |
| 3 | RGBA/palette PNGs (`bike.png`, `wurst.png`) and label ordering risks | PNG files can contain 4 channels (RGBA) instead of 3 (RGB), and `lrn.dls.vocab` (`['bun', 'cat']`) is alphabetical rather than `[cat, bun]`. | Normalized every PIL input with `img.convert("RGB")` before `PILImage.create()`, and mapped `lrn.dls.vocab` by lowercase label name instead of fixed positional indices. |
| 4 | `gradio` missing in `katzen` mamba environment & sandbox path visibility | `katzen` had `fastai 2.8.12` and `torch 2.15.0+cu132` but not `gradio`; `/home/andre/miniforge3` is outside the default sandbox mount. | Installed `gradio 6.33.0` into `/home/andre/miniforge3/envs/katzen`, added `gradio>=4.0.0` to `requirements.txt`, and ran verification commands in `katzen`. |

---

## 3. Current Repository & Verification State

- **Files Created / Modified**:
  - [`app.py`](../app.py) (new: single-file German Gradio dual-model comparison app).
  - [`requirements.txt`](../requirements.txt) (added `gradio>=4.0.0`).
  - [`README.md`](../README.md) (added `app.py` description and local launch instructions in Ukrainian).
  - [`sessions/session_08_summary.md`](session_08_summary.md) (this summary).
- **Verified in `mamba` `katzen` Environment (`Python 3.13`, `fastai 2.8.12`, `torch 2.15.0+cu132`, `gradio 6.33.0`)**:
  - Module import (`import app`) and `None`-input guard (`predict_both(None)`) succeeded.
  - Inference verified on all 3 sample images:
    - `testing_images/katzebroetchen.jpg`: ResNet-34 -> `Keines von beiden` (`Katze`: 0.0088, `Brötchen`: 0.3526) | Scratch -> `Keines von beiden` (`Katze`: 0.3210, `Brötchen`: 0.2394).
    - `testing_images/bike.png`: ResNet-34 -> `Keines von beiden` (`Katze`: 0.0390, `Brötchen`: 0.0054) | Scratch -> `Keines von beiden` (`Katze`: 0.0140, `Brötchen`: 0.2315).
    - `testing_images/wurst.png`: ResNet-34 -> `Brötchen` (`Katze`: 0.0052, `Brötchen`: 0.9994) | Scratch -> `Brötchen` (`Katze`: 0.0515, `Brötchen`: 0.9106).
  - Local Gradio server startup verified: `app.demo.launch(prevent_thread_lock=True)` bound to `http://127.0.0.1:7860/`, returned `HTTP 200`, and closed cleanly.

---

## 4. Next Steps / Open Issues (Session 9 Handoff)

1. **Interactive Browser Iteration**:
   - Run `/home/andre/miniforge3/envs/katzen/bin/python app.py` and test additional real-world cat, bun, and ambiguous images in the browser to refine the German UI/UX if needed.
2. **Hugging Face Spaces Deployment (Session 9)**:
   - Create a Hugging Face Space (Gradio SDK), configure **Git LFS** for `models/cat_or_bun_multilabel_model.pkl` (83.43 MB) and `models/cat_or_bun_scratch_model.pkl` (1.55 MB), and verify `requirements.txt` compatibility on the Spaces runtime (pruning notebook-only dependencies if needed).
