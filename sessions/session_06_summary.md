# Session 6 Summary: From-Scratch Custom CNN Comparison & Dual-Model Export

**Date**: November 29, 2026  
**Project**: *Katzen oder Brötchen* (Coursework Image Classifier)  
**Notebooks**: [`cat_or_bun_classifier.ipynb`](../cat_or_bun_classifier.ipynb)  
**Documentation**: [`README.md`](../README.md)

---

## 1. Key Outcomes & Architectural Decisions

1. **Conceptual Alignment (Transfer Learning vs. Training from Scratch)**:
   - Evaluated whether a non-ResNet model trained purely on the downloaded dataset (`data/cats_and_buns/`: 176 `cat` + 167 `bun` = 343 images) will work.
   - Concluded that a scratch-trained CNN is an ideal educational ablation experiment: it will run quickly and train, but with only ~275 training images (80/20 split) it is expected to achieve noticeably lower validation accuracy than ImageNet-pretrained ResNet, empirically demonstrating why transfer learning is essential on small datasets.

2. **Section 10c: Custom Scratch CNN (`cat_or_bun_classifier.ipynb`)**:
   - Inserted Section **10c** directly *after* Section **10b** (*Filter Noisy Images & Clean Retrain*), guaranteeing that the scratch model trains on the cleaned `dls` DataLoaders.
   - Implemented `build_scratch_cnn(num_classes)` using purely standard `torch.nn.Sequential` layers (`Conv2d` 3→32→64→128→256, `BatchNorm2d`, `ReLU`, `MaxPool2d`, `AdaptiveAvgPool2d`, `Flatten`, `Dropout(0.3)`, `Linear`).
   - **Why `nn.Sequential` instead of a custom `nn.Module` subclass**: Lessons from Session 5 showed that custom `__main__` symbols in a pickled `Learner` require redefining those symbols in `cat_or_bun_tester.ipynb`. Using standard `torch.nn` layers avoids any custom `__main__` class dependency during `load_learner()`.
   - Configured `learn_scratch` with the exact same `dls`, `BCEWithLogitsLossFlat()`, `accuracy_multi(thresh=THRESH)`, and `active_cbs` (`MemoryGuardCallback` on CPU), trained for 10 epochs via `fit_one_cycle(10, lr_max=1e-3)`.
   - Added an apples-to-apples validation comparison printout (Val Loss, Val Accuracy, Parameter Count) and a 2-panel side-by-side bar chart (`Pretrained ResNet` vs. `Custom Scratch CNN`).

3. **Section 11 & Section 12: Dual-Model Export & Verification**:
   - Updated Section 11 to export **both** models into `models/`:
     - `models/cat_or_bun_multilabel_model.pkl` (Pretrained ResNet)
     - `models/cat_or_bun_scratch_model.pkl` (Custom Scratch CNN)
   - Updated Section 12 to load both `.pkl` bundles independently via `load_learner()` and render a 3-panel comparison (`Input Image | Pretrained ResNet | Custom Scratch CNN`) as an immediate serialization sanity check.

4. **Colab Runtime & Image Acquisition Fixes**:
   - Silenced the Python 3.13 `jupyter_client/session.py` `datetime.utcnow()` `DeprecationWarning` spam in Cell 2 using a targeted `warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"jupyter_client\\.session")`.
   - Switched primary `search_images()` in Cell 4 from Bing scraping to the **Wikimedia Commons API** (`commons.wikimedia.org/w/api.php`, filtering `image/jpeg` / `image/png` and `width >= 300, height >= 300`), keeping Bing and DuckDuckGo (`ddgs` / `duckduckgo_search`) as fallbacks.
   - Updated `category_queries` in Cell 6 for cleaner Commons/search matching and added a post-download size/dimension filter in Cell 8 (`< 8 KB` or `< 128×128 px`) to prune hotlink-blocked placeholder banners.

5. **Documentation Sync**:
   - Updated [`README.md`](../README.md) (in Ukrainian) to document Section 10c and `models/cat_or_bun_scratch_model.pkl`.

---

## 2. Challenges & Errors Encountered (and Resolutions)

| # | Challenge / Error | Root Cause | Resolution |
|---|---|---|---|
| 1 | Risk of `AttributeError` when loading `cat_or_bun_scratch_model.pkl` in `cat_or_bun_tester.ipynb` | Pickling a custom `class ScratchCNN(nn.Module)` defined in `__main__` binds the `.pkl` file to `__main__.ScratchCNN`. | Built the scratch CNN via `build_scratch_cnn()` returning a pure `torch.nn.Sequential` of standard PyTorch layers, eliminating custom `__main__` class dependencies. |
| 2 | Ordering dependency with noisy-image cleaning | Training the scratch CNN before Section 10b would train it on uncleaned web scrapes rather than the cleaned dataset. | Placed Section 10c immediately *after* Section 10b so `learn_scratch` uses the rebuilt/cleaned `dls`. |
| 3 | **Colab Python 3.13**: `DeprecationWarning: datetime.datetime.utcnow() is deprecated` printed 1000+ times from `jupyter_client/session.py:203` | Colab's Python 3.13 runtime emits `utcnow()` deprecation warnings on every `jupyter_client` IOPub message. | Added targeted `warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"jupyter_client\\.session")` in Cell 2. |
| 4 | **Colab Scraping**: Bing `images/async` returned empty responses and scraped URLs produced random text/off-topic placeholder banners | Datacenter IPs (Google Colab) are rate-limited/CAPTCHA-blocked by Bing/DuckDuckGo, and third-party sites return hotlink-blocked text banners that pass `verify_images()`. | Replaced primary `search_images()` with Wikimedia Commons API (`image/jpeg`/`image/png`, `>=300×300`), kept Bing/DDGS fallbacks, and added `< 8 KB` / `< 128 px` pruning in Cell 8. |
| 5 | **Environment**: Sandbox Python lacks FastAI / PyTorch runtime (`katzen` mamba environment) | Same sandbox limitation as Session 5; live notebook execution could not be run directly by the agent. | Validated JSON structure and Python AST across all 15 code cells in `cat_or_bun_classifier.ipynb`; user will execute the notebook in their `katzen` / Colab environment. |

---

## 3. Current Repository & Verification State

- **Files Modified / Created**:
  - [`cat_or_bun_classifier.ipynb`](../cat_or_bun_classifier.ipynb) (30 cells total, 15 code cells).
  - [`README.md`](../README.md) (updated project structure and `models/` description).
  - [`sessions/session_06_summary.md`](session_06_summary.md).
- **Verified**:
  - `cat_or_bun_classifier.ipynb`: JSON and Python AST validated across all 15 code cells via `python3` in sandbox.
  - Live training & export of `models/cat_or_bun_scratch_model.pkl`: **Pending user execution** in `katzen` / Colab.

---

## 4. Next Steps / Open Issues

1. **Execute [`cat_or_bun_classifier.ipynb`](../cat_or_bun_classifier.ipynb)**:
   - Run the notebook (including Section 10b cleaning if desired, Section 10c scratch CNN training, and Section 11 dual export) to generate both `models/cat_or_bun_multilabel_model.pkl` and `models/cat_or_bun_scratch_model.pkl`.
2. **Integrate into [`cat_or_bun_tester.ipynb`](../cat_or_bun_tester.ipynb)**:
   - Add `Custom Scratch CNN (No ResNet)` (`models/cat_or_bun_scratch_model.pkl`) to `MODEL_SPECS` in [`cat_or_bun_tester.ipynb`](../cat_or_bun_tester.ipynb) so all models can be compared side-by-side on `testing_images/` and user uploads.
3. **Report & Presentation Material**:
   - Capture the Section 10c validation comparison chart (ResNet vs. Scratch CNN) and `cat_or_bun_tester.ipynb` outputs for the final coursework report and presentation.
