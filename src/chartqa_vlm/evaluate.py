"""Evaluate the base or fine-tuned model on ChartQA with relaxed accuracy.

Runs batched greedy generation over the (seeded, deterministic) test
subsample, decodes only the newly generated tokens, and reports overall
accuracy plus the human-written / machine-augmented question breakdown.
"""

from __future__ import annotations

import argparse
import json
import logging

from tqdm import tqdm

from . import setup_logging
from .config import Config, load_config
from .data import build_messages, ensure_rgb, first_label, load_split
from .metrics import relaxed_match, summarize

logger = logging.getLogger(__name__)

PREDICTION_SAMPLE_ROWS = 50


def decode_prediction(tokenizer, generated_ids) -> list[str]:
    """Decode generated continuation tokens: first line, stripped."""
    texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    return [text.split("\n")[0].strip() for text in texts]


def run_evaluation(
    cfg: Config, variant: str = "base", limit: int | None = None, split: str = "test"
) -> dict:
    """Evaluate one variant and write metrics + predictions artifacts.

    Args:
        cfg: Run configuration.
        variant: ``"base"`` for the pretrained model, ``"finetuned"`` for the
            LoRA adapter saved at ``outputs/<run_name>/adapter``.
        limit: Optionally evaluate only the first ``limit`` test examples.
        split: Dataset split to evaluate (default ``test``).

    Returns:
        The metrics dictionary that was written to ``reports/<run>/metrics_<variant>.json``.
    """
    if variant not in {"base", "finetuned"}:
        raise ValueError(f"variant must be 'base' or 'finetuned', got {variant!r}")

    adapter_path = None
    if variant == "finetuned":
        adapter_path = cfg.output_dir / "adapter"
        if not (adapter_path / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"Fine-tuned adapter not found at {adapter_path}; run the training step first."
            )

    import torch

    from .modeling import load_model_and_processor, move_to_device, primary_device

    model, processor = load_model_and_processor(cfg, adapter_path=adapter_path, for_training=False)
    model.eval()

    # Left padding so that every sequence ends at the same position and
    # greedy generation starts from the last real token of each prompt.
    processor.tokenizer.padding_side = "left"

    device = primary_device(model)
    move_to_device(model, device)

    dataset = load_split(cfg, split)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    batch_size = cfg.eval.per_device_eval_batch_size
    records: list[dict] = []
    for start in tqdm(range(0, len(dataset), batch_size), desc=f"evaluate:{variant}"):
        rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        images = [ensure_rgb(row["image"]) for row in rows]
        prompts = [
            processor.apply_chat_template(
                build_messages(row["query"]), add_generation_prompt=True, tokenize=False
            )
            for row in rows
        ]
        inputs = processor(
            text=prompts,
            images=[[image] for image in images],
            return_tensors="pt",
            padding=True,
        ).to(device)

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=cfg.eval.max_new_tokens,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
        new_tokens = generated[:, inputs.input_ids.shape[1] :]
        preds = decode_prediction(processor.tokenizer, new_tokens)

        for offset, (row, pred) in enumerate(zip(rows, preds, strict=True)):
            target = first_label(row["label"])
            records.append(
                {
                    "index": start + offset,
                    "query": row["query"],
                    "target": target,
                    "pred": pred,
                    "correct": relaxed_match(pred, target),
                    "human_or_machine": int(row["human_or_machine"]),
                }
            )

    preds = [record["pred"] for record in records]
    targets = [record["target"] for record in records]
    flags = [record["human_or_machine"] for record in records]
    metrics = summarize(preds, targets, flags)
    metrics.update(
        {
            "run_name": cfg.run_name,
            "variant": variant,
            "model": cfg.model.name,
            "adapter": str(adapter_path) if adapter_path else None,
            "split": split,
        }
    )

    reports_dir = cfg.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = cfg.output_dir
    outputs_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = reports_dir / f"metrics_{variant}.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)

    sample_path = reports_dir / f"predictions_{variant}.jsonl"
    with open(sample_path, "w", encoding="utf-8") as fh:
        for record in records[:PREDICTION_SAMPLE_ROWS]:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    full_path = outputs_dir / f"predictions_{variant}.jsonl"
    with open(full_path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(
        "%s relaxed accuracy: %.4f (human %.4f / augmented %.4f, n=%d)",
        variant,
        metrics["relaxed_accuracy"],
        metrics["human"]["relaxed_accuracy"],
        metrics["augmented"]["relaxed_accuracy"],
        metrics["n"],
    )
    logger.info("Wrote %s, %s, %s", metrics_path, sample_path, full_path)
    return metrics


def main(argv: list[str] | None = None) -> None:
    """CLI: ``python -m chartqa_vlm.evaluate --config configs/smoke.yaml --variant base``."""
    parser = argparse.ArgumentParser(description="Evaluate base/finetuned VLM on ChartQA")
    parser.add_argument("--config", required=True, help="Path to a YAML config file")
    parser.add_argument("--variant", choices=["base", "finetuned"], default="base")
    parser.add_argument(
        "--limit", type=int, default=None, help="Evaluate only the first N examples"
    )
    parser.add_argument("--split", default="test", choices=["test", "val"])
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    run_evaluation(cfg, variant=args.variant, limit=args.limit, split=args.split)


if __name__ == "__main__":
    main()
