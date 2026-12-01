"""Typed configuration loaded from YAML files in ``configs/``.

Every section maps to a dataclass. Unknown keys raise a ``ValueError`` so that
typos in a config file fail fast instead of silently changing behaviour.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    """Which base VLM to load and how to pre-process images for it."""

    name: str
    # SmolVLM family: resize so the longest edge is at most this many pixels.
    image_longest_edge: int | None = 512
    # SmolVLM family: split large charts into sub-images (memory-hungry).
    do_image_splitting: bool = False
    # Qwen2-VL / Qwen2.5-VL family: token budget for a single image.
    min_pixels: int | None = None
    max_pixels: int | None = None
    # Quantize the base model to 4-bit (bitsandbytes) before LoRA.
    load_in_4bit: bool = False
    # "auto" picks bf16/fp16 on GPU (depending on support) and fp32 on CPU.
    dtype: str = "auto"


@dataclass
class DataConfig:
    """Dataset identity and the seeded subsample sizes used per split."""

    dataset_name: str = "HuggingFaceM4/ChartQA"
    n_train: int = 64
    n_val: int = 16
    n_test: int = 16


@dataclass
class TrainConfig:
    """LoRA hyper-parameters and HF ``TrainingArguments`` knobs."""

    # Exactly one of num_train_epochs / max_steps must be set.
    num_train_epochs: float | None = 1.0
    max_steps: int | None = None
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 2
    learning_rate: float = 1e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    gradient_checkpointing: bool = True
    logging_steps: int = 10
    eval_steps: int | None = None
    save_strategy: str = "no"
    dataloader_num_workers: int = 0
    max_length: int = 1024


@dataclass
class EvalConfig:
    """Greedy-generation evaluation settings."""

    per_device_eval_batch_size: int = 8
    max_new_tokens: int = 16


@dataclass
class Config:
    """Top-level configuration for one experiment run."""

    run_name: str
    seed: int = 42
    # "none" by default; "tensorboard" or "wandb" also allowed (no login required).
    report_to: str = "none"
    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(name="HuggingFaceTB/SmolVLM-256M-Instruct")
    )
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def output_dir(self) -> Path:
        """Large artifacts (adapter, checkpoints, full predictions)."""
        return Path("outputs") / self.run_name

    @property
    def reports_dir(self) -> Path:
        """Small, committable artifacts (metrics, plots, results.md)."""
        return Path("reports") / self.run_name


def _build_section(cls: type, data: dict[str, Any], where: str):
    """Instantiate a dataclass from a mapping, rejecting unknown keys."""
    valid = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - valid
    if unknown:
        raise ValueError(
            f"Unknown key(s) in '{where}' section of config: {sorted(unknown)}. "
            f"Valid keys are: {sorted(valid)}"
        )
    return cls(**data)


def config_from_dict(data: dict[str, Any]) -> Config:
    """Build a ``Config`` from an already-parsed mapping (validated)."""
    sections = {"model": ModelConfig, "data": DataConfig, "train": TrainConfig, "eval": EvalConfig}
    top_level = {"run_name", "seed", "report_to", *sections}
    unknown = set(data) - top_level
    if unknown:
        raise ValueError(
            f"Unknown top-level key(s) in config: {sorted(unknown)}. "
            f"Valid keys are: {sorted(top_level)}"
        )
    kwargs: dict[str, Any] = {}
    if "run_name" not in data:
        raise ValueError("'run_name' is required in the config file")
    for key in ("run_name", "seed", "report_to"):
        if key in data:
            kwargs[key] = data[key]
    for key, cls in sections.items():
        if key in data:
            kwargs[key] = _build_section(cls, data[key] or {}, key)
    cfg = Config(**kwargs)

    if not cfg.run_name or not str(cfg.run_name).strip():
        raise ValueError("'run_name' must be a non-empty string")
    epochs_set = cfg.train.num_train_epochs is not None
    steps_set = cfg.train.max_steps is not None
    if epochs_set == steps_set:
        raise ValueError(
            "train section: set exactly one of 'num_train_epochs' or 'max_steps' "
            f"(got num_train_epochs={cfg.train.num_train_epochs}, max_steps={cfg.train.max_steps})"
        )
    if cfg.report_to not in {"none", "tensorboard", "wandb"}:
        raise ValueError(f"report_to must be none/tensorboard/wandb, got {cfg.report_to!r}")
    if cfg.model.dtype not in {"auto", "float32", "float16", "bfloat16"}:
        raise ValueError(f"model.dtype must be auto/float32/..., got {cfg.model.dtype!r}")
    save_strategies = {"no", "steps", "epoch", "best"}
    if cfg.train.save_strategy not in save_strategies:
        # Guard against the YAML 1.1 pitfall where an unquoted `no` parses to False.
        raise ValueError(
            f"train.save_strategy must be one of {sorted(save_strategies)} "
            f"(quoted in YAML!), got {cfg.train.save_strategy!r}"
        )
    return cfg


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML config file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping at the top level")
    return config_from_dict(data)
