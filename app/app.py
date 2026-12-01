"""Gradio demo: upload a chart, ask a question, get an answer.

The model is loaded lazily on the first request so that ``--help`` and the
UI startup stay fast. Works with either a base model (``--base`` only) or a
LoRA-adapted model (``--adapter`` pointing at ``outputs/<run>/adapter``).

Usage::

    python app/app.py --base HuggingFaceTB/SmolVLM-256M-Instruct
    python app/app.py --base HuggingFaceTB/SmolVLM-500M-Instruct \
        --adapter outputs/local-smolvlm-500m/adapter
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger("chartqa_app")

# Make `import chartqa_vlm` work when running from a source checkout without installing.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chartqa_vlm.data import build_messages, ensure_rgb  # noqa: E402

_STATE: dict = {}


def load_model(base_model: str, adapter: str | None):
    """Load the processor/model pair once (heavy imports happen here)."""
    if "model" in _STATE:
        return _STATE["model"], _STATE["processor"]

    import torch
    import transformers
    from transformers import AutoProcessor

    auto_cls = getattr(
        transformers, "AutoModelForImageTextToText", None
    ) or transformers.AutoModelForVision2Seq
    dtype = (
        torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16 if torch.cuda.is_available()
        else torch.float32
    )
    logger.info("Loading %s (dtype=%s, adapter=%s)...", base_model, dtype, adapter)
    processor = AutoProcessor.from_pretrained(base_model)

    # Match the family-specific image settings used during fine-tuning.
    from chartqa_vlm.modeling import detect_family

    family = detect_family(base_model)
    if family == "smolvlm" and processor.image_processor is not None:
        patch = getattr(processor.image_processor, "max_image_size", None)
        patch_edge = patch.get("longest_edge") if isinstance(patch, dict) else 512
        processor.image_processor.size = {"longest_edge": patch_edge}
    elif family == "qwen2vl" and processor.image_processor is not None:
        size = dict(processor.image_processor.size or {})
        size.setdefault("shortest_edge", 200704)
        size.setdefault("longest_edge", 501760)
        processor.image_processor.size = size

    model = auto_cls.from_pretrained(base_model, dtype=dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        logger.info("Attached LoRA adapter from %s", adapter)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not getattr(model, "hf_device_map", None):
        model.to(device)
    _STATE["model"] = model
    _STATE["processor"] = processor
    logger.info("Model ready on %s", device)
    return model, processor


def answer_question(
    image, question: str, base_model: str, adapter: str | None, max_new_tokens: int = 32
) -> str:
    """Generate an answer for one uploaded chart + question."""
    if image is None:
        return "Please upload a chart image first."
    question = (question or "").strip()
    if not question:
        return "Please type a question about the chart."

    import torch

    model, processor = load_model(base_model, adapter)
    processor.tokenizer.padding_side = "left"
    device = next(model.parameters()).device
    prompt = processor.apply_chat_template(
        build_messages(question), add_generation_prompt=True, tokenize=False
    )
    inputs = processor(
        text=[prompt], images=[[ensure_rgb(image)]], return_tensors="pt", padding=True
    ).to(device)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    new_tokens = generated[:, inputs.input_ids.shape[1] :]
    text = processor.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]
    return text.split("\n")[0].strip() or "(empty answer)"


def build_demo(base_model: str, adapter: str | None):
    """Build the Gradio interface."""
    import gradio as gr

    with gr.Blocks(title="ChartQA VLM demo") as demo:
        gr.Markdown(
            "# ChartQA VLM demo\n"
            "Upload a chart image, ask a question in English, and the "
            f"vision-language model (`{base_model}`"
            + (f" + LoRA adapter `{adapter}`" if adapter else "")
            + ") will answer with a word or number."
        )
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", label="Chart image")
                question_input = gr.Textbox(
                    label="Question", placeholder="What is the value of the blue bar in 2020?"
                )
                submit = gr.Button("Answer", variant="primary")
            with gr.Column():
                answer_output = gr.Textbox(label="Answer", interactive=False)
        gr.Examples(
            examples=[
                ["What is the sum of all values?"],
                ["Which year has the highest value?"],
            ],
            inputs=[question_input],
            label="Example question styles",
        )
        submit.click(
            answer_question,
            inputs=[image_input, question_input],
            outputs=answer_output,
        )
    return demo


def main() -> None:
    """CLI entry point for the Gradio app."""
    parser = argparse.ArgumentParser(description="Gradio demo for ChartQA VLM")
    parser.add_argument(
        "--base", required=True, help="Base model id, e.g. HuggingFaceTB/SmolVLM-256M-Instruct"
    )
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = build_demo(args.base, args.adapter)
    demo.queue()
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
