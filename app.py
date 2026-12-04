"""Local & Hugging Face Spaces Gradio app for 'Katzen oder Brötchen'.

Compares Pretrained ResNet-34 vs. Custom Scratch CNN side-by-side using
independent Sigmoid probabilities (MultiCategoryBlock) and German UI labels.
"""

from pathlib import Path
import sys
import warnings

# Silence PyTorch's internal TorchScript deprecation warning triggered on FastAI import
warnings.filterwarnings("ignore", category=FutureWarning, message=r".*torch\.jit\.script.*")

import gradio as gr
from fastai.vision.all import PILImage, load_learner, parent_label

THRESH = 0.50

MODEL_SPECS = [
    ("Pretrained ResNet-34", Path("models/cat_or_bun_multilabel_model.pkl")),
    ("Custom Scratch CNN", Path("models/cat_or_bun_scratch_model.pkl")),
]

EXAMPLES = [
    "testing_images/katzebroetchen.jpg",
    "testing_images/bike.png",
    "testing_images/wurst.png",
]


def get_multi_labels(img_path):
    """Map 'cat'/'bun' directories to single-element lists and 'other' to [] (for unpickling)."""
    lbl = parent_label(img_path)
    return [] if lbl == "other" else [lbl]


# Register on __main__ so load_learner() works both via `python app.py` and ASGI/Gradio CLI imports.
sys.modules["__main__"].get_multi_labels = get_multi_labels


def load_models():
    """Load both serialized FastAI learners onto CPU."""
    loaded = {}
    for name, path in MODEL_SPECS:
        if not path.exists():
            raise FileNotFoundError(
                f"Modelldatei nicht gefunden: '{path}'. "
                "Bitte zuerst die trainierten .pkl-Modelle in 'models/' bereitstellen."
            )
        loaded[name] = load_learner(path, cpu=True)
    return loaded


LEARNERS = load_models()


def format_verdict(p_cat: float, p_bun: float, thresh: float = THRESH) -> str:
    """Convert independent Sigmoid probabilities into a German 4-state verdict."""
    is_cat = p_cat >= thresh
    is_bun = p_bun >= thresh
    if is_cat and is_bun:
        return "Beides (Katze & Brötchen)"
    if is_cat:
        return "Katze"
    if is_bun:
        return "Brötchen"
    return "Keines von beiden"


def predict_one(learner, fastai_img):
    """Run inference on a single learner and return (verdict, German probability dict)."""
    _, _, probs = learner.predict(fastai_img)
    vocab_probs = {str(lbl).lower(): float(prob) for lbl, prob in zip(learner.dls.vocab, probs)}
    p_cat = vocab_probs.get("cat", 0.0)
    p_bun = vocab_probs.get("bun", 0.0)
    verdict = format_verdict(p_cat, p_bun)
    return verdict, {"Katze": p_cat, "Brötchen": p_bun}


def predict_both(img):
    """Run both models on the uploaded PIL image and return side-by-side German outputs."""
    if img is None:
        return "Bitte zuerst ein Bild hochladen.", "", {}, "", {}

    fastai_img = PILImage.create(img.convert("RGB"))
    results = {name: predict_one(learner, fastai_img) for name, learner in LEARNERS.items()}

    resnet_verdict, resnet_probs = results["Pretrained ResNet-34"]
    scratch_verdict, scratch_probs = results["Custom Scratch CNN"]

    if resnet_verdict == scratch_verdict:
        comparison = f"**Vergleich:** Beide Modelle sind sich einig (**{resnet_verdict}**)."
    else:
        comparison = (
            f"**Vergleich:** Modelle weichen ab — "
            f"ResNet-34: **{resnet_verdict}** | Scratch CNN: **{scratch_verdict}**."
        )

    return comparison, resnet_verdict, resnet_probs, scratch_verdict, scratch_probs


def reset_ui():
    """Clear the image input and all prediction outputs."""
    return None, "", "", {}, "", {}


with gr.Blocks(title="Katzen oder Brötchen — Modellvergleich") as demo:
    gr.Markdown(
        "# Katzen oder Brötchen — Modellvergleich\n"
        "Direkter Vergleich zwischen **Transfer Learning (Pretrained ResNet-34)** und "
        "**Training von Grund auf (Custom Scratch CNN)**. Beide Modelle nutzen unabhängige "
        "Sigmoid-Wahrscheinlichkeiten (50 %-Schwelle), sodass auch *Beides* oder *Keines von beiden* möglich ist."
    )

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="pil", label="Bild hochladen")
            with gr.Row():
                analyze_btn = gr.Button("Analysieren", variant="primary")
                clear_btn = gr.Button("Zurücksetzen")
            gr.Examples(
                examples=EXAMPLES,
                inputs=img_input,
                label="Beispielbilder",
                cache_examples=False,
            )

        with gr.Column(scale=2):
            comparison_md = gr.Markdown("")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Pretrained ResNet-34")
                    resnet_verdict = gr.Textbox(label="Ergebnis (50 %-Schwelle)", interactive=False)
                    resnet_probs = gr.Label(
                        label="Unabhängige Sigmoid-Wahrscheinlichkeiten",
                        num_top_classes=2,
                    )
                with gr.Column():
                    gr.Markdown("### Custom Scratch CNN")
                    scratch_verdict = gr.Textbox(label="Ergebnis (50 %-Schwelle)", interactive=False)
                    scratch_probs = gr.Label(
                        label="Unabhängige Sigmoid-Wahrscheinlichkeiten",
                        num_top_classes=2,
                    )

    outputs = [comparison_md, resnet_verdict, resnet_probs, scratch_verdict, scratch_probs]
    analyze_btn.click(fn=predict_both, inputs=img_input, outputs=outputs)
    img_input.change(fn=predict_both, inputs=img_input, outputs=outputs)
    clear_btn.click(fn=reset_ui, inputs=None, outputs=[img_input, *outputs])


if __name__ == "__main__":
    demo.launch()
