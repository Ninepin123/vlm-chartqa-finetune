"""LoRA fine-tuning of the language model on ChartQA.

Only the language model's attention/MLP projections receive LoRA adapters;
the vision encoder stays frozen. Uses the Hugging Face ``Trainer`` with the
custom :class:`~chartqa_vlm.collator.VLMCollator` so that the loss is computed
on the assistant answer tokens only.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

from . import setup_logging
from .collator import VLMCollator
from .config import Config, load_config
from .data import load_splits

logger = logging.getLogger(__name__)

#: LoRA target projections (suffixes of module paths inside the language model).
TARGET_PROJECTION = re.compile(r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")

#: Substrings identifying vision modules that must never be adapted.
VISION_MARKERS = ("vision", "visual")


def build_lora_target_modules(model) -> list[str]:
    """Collect language-model projection module names for LoRA.

    Matches q/k/v/o and gate/up/down projections while excluding anything in
    the vision tower (module paths containing 'vision' or 'visual').
    """
    targets: set[str] = set()
    for name, _module in model.named_modules():
        lowered = name.lower()
        if any(marker in lowered for marker in VISION_MARKERS):
            continue
        if TARGET_PROJECTION.search(name):
            targets.add(name)
    return sorted(targets)


def count_trainable(model) -> tuple[int, int]:
    """Return ``(trainable_params, total_params)``."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def estimate_total_steps(cfg: Config, n_train: int) -> int:
    """Rough optimizer step count, used to derive warmup steps."""
    import math

    if cfg.train.max_steps:
        return cfg.train.max_steps
    micro = max(1, cfg.train.per_device_train_batch_size * cfg.train.gradient_accumulation_steps)
    epochs = cfg.train.num_train_epochs or 1.0
    return max(1, math.ceil(n_train * epochs / micro))


def train_arguments(cfg: Config, n_train: int):
    """Build ``TrainingArguments`` from the config (dtype auto-detected)."""
    import torch
    from transformers import TrainingArguments

    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = use_cuda and not use_bf16
    warmup_steps = int(round(cfg.train.warmup_ratio * estimate_total_steps(cfg, n_train)))

    kwargs: dict = {
        "output_dir": str(cfg.output_dir / "training"),
        "per_device_train_batch_size": cfg.train.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.train.gradient_accumulation_steps,
        "learning_rate": cfg.train.learning_rate,
        "lr_scheduler_type": cfg.train.lr_scheduler_type,
        "warmup_steps": warmup_steps,
        "weight_decay": cfg.train.weight_decay,
        "max_grad_norm": cfg.train.max_grad_norm,
        "logging_steps": cfg.train.logging_steps,
        "save_strategy": cfg.train.save_strategy,
        "save_total_limit": 1,
        "remove_unused_columns": False,
        "dataloader_num_workers": cfg.train.dataloader_num_workers,
        "seed": cfg.seed,
        "data_seed": cfg.seed,
        "report_to": [] if cfg.report_to == "none" else [cfg.report_to],
        "label_names": ["labels"],
        "bf16": use_bf16,
        "fp16": use_fp16,
    }
    if cfg.train.max_steps:
        kwargs["max_steps"] = cfg.train.max_steps
    else:
        kwargs["num_train_epochs"] = cfg.train.num_train_epochs
    if validation_size(cfg) > 0:
        kwargs["eval_strategy"] = "steps"
        kwargs["eval_steps"] = cfg.train.eval_steps or cfg.train.logging_steps
        kwargs["per_device_eval_batch_size"] = cfg.eval.per_device_eval_batch_size
    else:
        kwargs["eval_strategy"] = "no"
    if cfg.train.gradient_checkpointing:
        kwargs["gradient_checkpointing"] = True
        # Required for PEFT: the reentrant implementation needs input grads.
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return TrainingArguments(**kwargs)


def validation_size(cfg: Config) -> int:
    """Size of the validation subset (0 disables evaluation during training)."""
    return cfg.data.n_val or 0


def plot_loss_curve(log_history: list[dict], path: Path) -> Path | None:
    """Plot training (and evaluation) loss curves with matplotlib (Agg backend)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plotstyle import INK, SERIES_COLORS, style_axes

    train = [(e.get("step"), e["loss"]) for e in log_history if "loss" in e]
    evals = [(e.get("step"), e["eval_loss"]) for e in log_history if "eval_loss" in e]
    if not train and not evals:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if train:
        steps, losses = zip(*train, strict=True)
        ax.plot(
            steps, losses, color=SERIES_COLORS[0], linewidth=2,
            marker="o", markersize=4, label="train loss",
        )
    if evals:
        steps, losses = zip(*evals, strict=True)
        ax.plot(
            steps, losses, color=SERIES_COLORS[1], linewidth=2,
            marker="s", markersize=4, label="eval loss",
        )
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("Training loss curve")
    ax.legend(frameon=False, labelcolor=INK)
    style_axes(ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_training(cfg: Config, push_to_hub: str | None = None) -> Path:
    """Run LoRA fine-tuning; save the adapter and the training reports.

    Returns the adapter directory path.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, set_seed

    set_seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    splits = load_splits(cfg)
    train_ds = splits["train"]
    val_ds = splits["val"]

    from .modeling import load_model_and_processor

    model, processor = load_model_and_processor(cfg, for_training=True)

    target_modules = build_lora_target_modules(model)
    if not target_modules:
        raise RuntimeError(
            "No LoRA target modules found in the language model; "
            "check TARGET_PROJECTION against model.named_modules()."
        )
    logger.info(
        "LoRA will adapt %d language-model modules (e.g. %s ...)",
        len(target_modules),
        target_modules[:3],
    )

    lora_config = LoraConfig(
        r=cfg.train.lora_r,
        lora_alpha=cfg.train.lora_alpha,
        lora_dropout=cfg.train.lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    trainable, total = count_trainable(model)
    logger.info(
        "Trainable parameters: %d (%.2f%% of %d)",
        trainable,
        100 * trainable / total,
        total,
    )

    collator = VLMCollator(processor, max_length=cfg.train.max_length)
    args = train_arguments(cfg, len(train_ds))

    trainer = Trainer(
        model=model,
        args=args,
        data_collator=collator,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) else None,
        processing_class=processor,
    )

    start = time.perf_counter()
    trainer.train()
    runtime_seconds = time.perf_counter() - start

    adapter_dir = cfg.output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    logger.info("Saved adapter and processor to %s", adapter_dir)

    reports_dir = cfg.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_history = list(trainer.state.log_history)
    with open(reports_dir / "log_history.json", "w", encoding="utf-8") as fh:
        json.dump(log_history, fh, indent=2)
    plot_loss_curve(log_history, reports_dir / "loss_curve.png")

    peak_gb = None
    if torch.cuda.is_available():
        peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    summary = {
        "run_name": cfg.run_name,
        "model": cfg.model.name,
        "adapter_dir": str(adapter_dir),
        "runtime_seconds": round(runtime_seconds, 1),
        "peak_gpu_memory_gib": peak_gb,
        "trainable_parameters": trainable,
        "trainable_parameters_pct": round(100 * trainable / total, 4),
        "total_parameters": total,
        "lora_target_modules": len(target_modules),
        "global_step": trainer.state.global_step,
        "hyperparameters": {
            "lora_r": cfg.train.lora_r,
            "lora_alpha": cfg.train.lora_alpha,
            "lora_dropout": cfg.train.lora_dropout,
            "learning_rate": cfg.train.learning_rate,
            "lr_scheduler_type": cfg.train.lr_scheduler_type,
            "warmup_ratio": cfg.train.warmup_ratio,
            "num_train_epochs": cfg.train.num_train_epochs,
            "max_steps": cfg.train.max_steps,
            "per_device_train_batch_size": cfg.train.per_device_train_batch_size,
            "gradient_accumulation_steps": cfg.train.gradient_accumulation_steps,
            "max_length": cfg.train.max_length,
            "gradient_checkpointing": cfg.train.gradient_checkpointing,
            "load_in_4bit": cfg.model.load_in_4bit,
            "image_longest_edge": cfg.model.image_longest_edge,
            "min_pixels": cfg.model.min_pixels,
            "max_pixels": cfg.model.max_pixels,
        },
        "data": {"n_train": len(train_ds), "n_val": len(val_ds)},
        "seed": cfg.seed,
    }
    with open(reports_dir / "train_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    logger.info(
        "Training done in %.0fs (peak GPU %.3f GiB). Reports: %s",
        runtime_seconds,
        peak_gb or 0.0,
        reports_dir,
    )

    if push_to_hub:
        _push_adapter(model, processor, push_to_hub)

    return adapter_dir


def _push_adapter(model, processor, repo_id: str) -> None:
    """Optionally push the adapter + processor to the HF Hub (HF_TOKEN from env)."""
    import os

    token = os.environ.get("HF_TOKEN")
    logger.info("Pushing adapter to the Hugging Face Hub as %s", repo_id)
    model.push_to_hub(repo_id, token=token)
    processor.push_to_hub(repo_id, token=token)


def main(argv: list[str] | None = None) -> None:
    """CLI: ``python -m chartqa_vlm.train --config configs/smoke.yaml``."""
    parser = argparse.ArgumentParser(description="LoRA fine-tune a VLM on ChartQA")
    parser.add_argument("--config", required=True, help="Path to a YAML config file")
    parser.add_argument(
        "--push-to-hub",
        metavar="REPO_ID",
        default=None,
        help="Optionally push the adapter to the HF Hub (uses HF_TOKEN from env)",
    )
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    run_training(cfg, push_to_hub=args.push_to_hub)


if __name__ == "__main__":
    main()
