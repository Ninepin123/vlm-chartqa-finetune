"""Batch collator for VLM fine-tuning.

For every example we render two chat texts with the processor's chat
template: the *full* text (prompt + assistant answer) used for the model
input, and the *prompt-only* text used to determine how many leading tokens
must be masked out of the loss. Labels therefore cover only the assistant
answer tokens; padding tokens and image placeholder tokens are always masked.

The masking logic lives in the pure function :func:`mask_labels` so it can be
unit-tested without downloading any model.
"""

from __future__ import annotations

from typing import Any

import torch

from .data import build_messages, ensure_rgb, first_label

#: Placeholder tokens used by the supported VLM families, replaced by image
#: features inside the model and therefore never valid loss targets.
IMAGE_TOKEN_STRINGS = ("<image>", "<|image_pad|>", "<|video_pad|>", "<fake_token_around_image>")


def collect_image_token_ids(tokenizer) -> set[int]:
    """Collect vocab ids of image/video placeholder tokens that exist in ``tokenizer``."""
    ids: set[int] = set()
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for token in IMAGE_TOKEN_STRINGS:
        try:
            token_id = tokenizer.convert_tokens_to_ids(token)
        except Exception:  # pragma: no cover - defensive, tokenizers vary
            continue
        if isinstance(token_id, int) and token_id >= 0 and token_id != unk_id:
            ids.add(token_id)
    return ids


def mask_labels(
    input_ids: torch.Tensor,
    prompt_lengths: list[int],
    pad_token_id: int | None,
    image_token_ids: set[int] | None = None,
    padding_side: str = "right",
) -> torch.Tensor:
    """Build loss labels from a padded batch of token ids.

    The returned labels equal ``input_ids`` except that -100 is written at:

    * every position whose token is the padding token,
    * every position whose token is an image/video placeholder,
    * every position belonging to the prompt: the first ``prompt_lengths[i]``
      real tokens of the row. With right padding they start at position 0;
      with left padding they start right after the leading pad tokens
      (a chat row is always ``[pads] prompt answer``).

    Prompt lengths longer than the (possibly truncated) sequence are clamped.
    """
    if input_ids.dim() != 2:
        shape = tuple(input_ids.shape)
        raise ValueError(f"input_ids must be 2-D (batch, seq_len), got shape {shape}")
    labels = input_ids.clone()
    seq_len = labels.shape[1]

    if pad_token_id is not None:
        labels[labels == pad_token_id] = -100

    if image_token_ids:
        for token_id in image_token_ids:
            labels[labels == token_id] = -100

    if padding_side not in ("right", "left"):
        raise ValueError(f"padding_side must be 'right' or 'left', got {padding_side!r}")
    for row, length in enumerate(prompt_lengths):
        length = int(length)
        if length <= 0:
            continue
        length = min(length, seq_len)  # clamp when the sequence was truncated
        start = 0
        if padding_side == "left" and pad_token_id is not None:
            while start < seq_len and int(input_ids[row, start]) == pad_token_id:
                start += 1
        labels[row, start : min(start + length, seq_len)] = -100
    return labels


class VLMCollator:
    """Collates dataset rows into model-ready batches with answer-only labels."""

    def __init__(self, processor, max_length: int = 1024):
        self.processor = processor
        self.max_length = max_length
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.pad_token_id = self.tokenizer.pad_token_id
        self.image_token_ids = collect_image_token_ids(self.tokenizer)
        # Training batches are always right-padded; evaluation switches the shared
        # tokenizer to left padding, so the collator re-asserts this on every call.
        self.padding_side = "right"

    def render_texts(self, examples: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
        """Render (full, prompt-only) chat texts for a list of dataset rows."""
        full_texts: list[str] = []
        prompt_texts: list[str] = []
        for example in examples:
            query = example["query"]
            answer = first_label(example["label"])
            full_texts.append(
                self.processor.apply_chat_template(
                    build_messages(query, answer=answer),
                    add_generation_prompt=False,
                    tokenize=False,
                )
            )
            prompt_texts.append(
                self.processor.apply_chat_template(
                    build_messages(query),
                    add_generation_prompt=True,
                    tokenize=False,
                )
            )
        return full_texts, prompt_texts

    def __call__(self, examples: list[dict[str, Any]]):
        """Build a padded tensor batch (input ids, masks, pixel values, labels)."""
        self.tokenizer.padding_side = self.padding_side
        images = [ensure_rgb(example["image"]) for example in examples]
        full_texts, prompt_texts = self.render_texts(examples)

        # Full sequences: the actual model inputs.
        batch = self.processor(
            text=full_texts,
            images=[[image] for image in images],
            return_tensors="pt",
            padding=True,
            truncation=self.max_length is not None,
            max_length=self.max_length,
        )

        # Prompt-only sequences in one extra batched call: the number of real
        # (non-pad) tokens per row is the prompt length used for masking.
        prompt_batch = self.processor(
            text=prompt_texts,
            images=[[image] for image in images],
            return_tensors="pt",
            padding=True,
            truncation=self.max_length is not None,
            max_length=self.max_length,
        )
        prompt_lengths = prompt_batch.attention_mask.sum(dim=1).tolist()

        batch["labels"] = mask_labels(
            batch.input_ids,
            prompt_lengths,
            self.pad_token_id,
            self.image_token_ids,
            self.padding_side,
        )
        return batch
