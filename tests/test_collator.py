"""Unit tests for label masking with hand-made tensors (no model downloads)."""

import pytest
import torch

from chartqa_vlm.collator import collect_image_token_ids, mask_labels

PAD = 0
IMG = 3


class _FakeTokenizer:
    """Minimal tokenizer stub: only what collect_image_token_ids needs."""

    def __init__(self, vocab, unk_token_id=None):
        self.vocab = vocab
        self.unk_token_id = unk_token_id

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token)


class TestMaskLabelsRightPadding:
    def test_prompt_tokens_masked(self):
        input_ids = torch.tensor([[5, 6, 7, 8, PAD, PAD]])
        labels = mask_labels(input_ids, [2], PAD, {IMG}, "right")
        assert labels.tolist() == [[-100, -100, 7, 8, -100, -100]]

    def test_batch_different_prompt_lengths(self):
        input_ids = torch.tensor(
            [
                [5, 6, 7, 8, PAD],
                [5, 6, 7, PAD, PAD],
            ]
        )
        labels = mask_labels(input_ids, [2, 2], PAD, {IMG}, "right")
        assert labels[0].tolist() == [-100, -100, 7, 8, -100]
        assert labels[1].tolist() == [-100, -100, 7, -100, -100]

    def test_prompt_covering_whole_sequence(self):
        input_ids = torch.tensor([[5, 6, 7, PAD, PAD]])
        labels = mask_labels(input_ids, [3], PAD, {IMG}, "right")
        assert labels.tolist() == [[-100, -100, -100, -100, -100]]

    def test_image_tokens_masked_everywhere(self):
        input_ids = torch.tensor([[5, IMG, 6, IMG, 7]])
        labels = mask_labels(input_ids, [1], PAD, {IMG}, "right")
        # Position 1 is both prompt and image; position 3 is image only.
        assert labels.tolist() == [[-100, -100, 6, -100, 7]]

    def test_without_image_tokens(self):
        input_ids = torch.tensor([[5, 6, 7]])
        labels = mask_labels(input_ids, [1], PAD, None, "right")
        assert labels.tolist() == [[-100, 6, 7]]


class TestMaskLabelsLeftPadding:
    def test_prompt_masked_after_leading_pads(self):
        input_ids = torch.tensor(
            [
                [5, 6, 7, 8, 9],
                [PAD, PAD, 5, 6, 7],
            ]
        )
        labels = mask_labels(input_ids, [2, 2], PAD, {IMG}, "left")
        # Left padding: a row is [pads] prompt answer, so the prompt starts right
        # after the pads and the answer tokens at the end stay as targets.
        assert labels[0].tolist() == [-100, -100, 7, 8, 9]
        assert labels[1].tolist() == [-100, -100, -100, -100, 7]

    def test_padding_always_masked(self):
        input_ids = torch.tensor([[PAD, 5, 6]])
        labels = mask_labels(input_ids, [0], PAD, set(), "left")
        assert labels.tolist() == [[-100, 5, 6]]


class TestMaskLabelsEdgeCases:
    def test_prompt_length_clamped_to_sequence(self):
        input_ids = torch.tensor([[5, 6, 7]])
        labels = mask_labels(input_ids, [99], PAD, set(), "right")
        assert labels.tolist() == [[-100, -100, -100]]

    def test_zero_prompt_length_keeps_everything(self):
        input_ids = torch.tensor([[5, 6, 7]])
        labels = mask_labels(input_ids, [0], PAD, set(), "right")
        assert labels.tolist() == [[5, 6, 7]]

    def test_input_not_mutated(self):
        input_ids = torch.tensor([[5, 6, 7, PAD]])
        before = input_ids.clone()
        mask_labels(input_ids, [2], PAD, set(), "right")
        assert torch.equal(input_ids, before)

    def test_invalid_shape_rejected(self):
        with pytest.raises(ValueError, match="2-D"):
            mask_labels(torch.tensor([1, 2, 3]), [1], PAD, set(), "right")

    def test_invalid_padding_side_rejected(self):
        with pytest.raises(ValueError, match="padding_side"):
            mask_labels(torch.tensor([[1, 2]]), [1], PAD, set(), "middle")


class TestCollectImageTokenIds:
    def test_known_tokens_collected(self):
        tok = _FakeTokenizer({"<image>": 7, "<|image_pad|>": 99})
        assert collect_image_token_ids(tok) == {7, 99}

    def test_unknown_tokens_skipped(self):
        tok = _FakeTokenizer({}, unk_token_id=0)
        assert collect_image_token_ids(tok) == set()

    def test_unk_fallback_not_treated_as_image(self):
        # Tokenizers that return unk_token_id for missing tokens must not
        # accidentally mask every unk token as an image placeholder.
        tok = _FakeTokenizer({"<image>": 7}, unk_token_id=0)
        tok.vocab["<|image_pad|>"] = 0  # missing -> unk id 0
        assert collect_image_token_ids(tok) == {7}
