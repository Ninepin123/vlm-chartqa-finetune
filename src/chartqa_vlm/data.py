"""ChartQA dataset loading and prompt construction.

Heavy imports (``datasets``) live inside the functions so that light-weight
consumers (tests, ``build_messages`` users such as the Gradio app) can import
this module quickly and without network access.

Images are never dumped to disk: the Hugging Face ``Dataset`` objects keep the
encoded images and decode them lazily on access.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .config import Config

logger = logging.getLogger(__name__)

ANSWER_INSTRUCTION = "Answer the question with a single word or number."

REQUIRED_COLUMNS = ("image", "query", "label", "human_or_machine")

#: Maps a config split name to the underlying ChartQA split.
SPLIT_NAMES = {"train": "train", "val": "val", "test": "test"}


def build_messages(query: str, answer: str | None = None) -> list[dict[str, Any]]:
    """Build the chat messages for one ChartQA example.

    The user message always contains the chart image followed by the question
    plus the instruction to answer with a single word or number. When
    ``answer`` is given (training/teacher-forcing), an assistant message with
    the answer text is appended; otherwise the messages can be rendered with
    ``add_generation_prompt=True`` for inference.
    """
    user_content = [
        {"type": "image"},
        {"type": "text", "text": f"{query}\n{ANSWER_INSTRUCTION}"},
    ]
    messages = [{"role": "user", "content": user_content}]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


def ensure_rgb(image):
    """Return the image converted to RGB mode (no-op if already RGB)."""
    if image is None:
        return image
    mode = getattr(image, "mode", "RGB")
    return image if mode == "RGB" else image.convert("RGB")


def first_label(label: Any) -> str:
    """Extract ``label[0]`` as the reference answer string."""
    if isinstance(label, (list, tuple)):
        if len(label) == 0:
            return ""
        return str(label[0])
    return str(label)


def subsample(dataset, n: int, seed: int):
    """Deterministically subsample a dataset to ``n`` rows using ``seed``."""
    if n is None or n >= len(dataset):
        return dataset
    return dataset.shuffle(seed=seed).select(range(n))


def load_split(cfg: Config, split: str):
    """Load one split (``train`` / ``val`` / ``test``), subsampled with the run seed."""
    from datasets import load_dataset  # heavy import, kept local

    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_NAMES)}")
    n = {
        "train": cfg.data.n_train,
        "val": cfg.data.n_val,
        "test": cfg.data.n_test,
    }[split]
    dataset = load_dataset(cfg.data.dataset_name, split=SPLIT_NAMES[split])
    dataset = subsample(dataset, n, cfg.seed)
    logger.info("Loaded split '%s' with %d examples (requested %s)", split, len(dataset), n)
    return dataset


def load_splits(cfg: Config) -> dict[str, Any]:
    """Load and validate the train/val/test splits used by the whole pipeline."""
    splits = {name: load_split(cfg, name) for name in SPLIT_NAMES}
    validate_splits(splits)
    return splits


def validate_splits(splits: dict[str, Any]) -> None:
    """Fail fast when the dataset does not have the expected schema."""
    for name, dataset in splits.items():
        missing = [col for col in REQUIRED_COLUMNS if col not in dataset.column_names]
        if missing:
            raise ValueError(
                f"Split '{name}' is missing expected column(s) {missing}; "
                f"found columns: {dataset.column_names}"
            )
    for name, dataset in splits.items():
        # An empty val split simply disables evaluation during training.
        if len(dataset) == 0 and name != "val":
            raise ValueError(f"Split '{name}' is empty")
    logger.info(
        "Dataset schema OK. Split sizes: %s",
        {name: len(ds) for name, ds in splits.items()},
    )


def write_data_summary(splits: dict[str, Any], path: str | Path) -> Path:
    """Write a small JSON summary (sizes, question origins) for the data step."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "splits": {
            name: {
                "n": len(ds),
                "n_human": sum(1 for flag in ds["human_or_machine"] if int(flag) == 0),
                "n_augmented": sum(1 for flag in ds["human_or_machine"] if int(flag) == 1),
            }
            for name, ds in splits.items()
        }
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return path
