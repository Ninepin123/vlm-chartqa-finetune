"""Unit tests for prompt construction (lightweight, offline)."""

from PIL import Image

from chartqa_vlm.data import ANSWER_INSTRUCTION, build_messages, ensure_rgb, first_label


class TestBuildMessages:
    def test_prompt_only(self):
        messages = build_messages("What is the title?")
        assert len(messages) == 1
        user = messages[0]
        assert user["role"] == "user"
        assert [part["type"] for part in user["content"]] == ["image", "text"]
        text_part = user["content"][1]
        assert text_part["text"].startswith("What is the title?")
        assert text_part["text"].endswith(ANSWER_INSTRUCTION)

    def test_with_answer(self):
        messages = build_messages("What is the title?", answer="Sales")
        assert len(messages) == 2
        assistant = messages[1]
        assert assistant["role"] == "assistant"
        assert assistant["content"] == [{"type": "text", "text": "Sales"}]

    def test_query_embedded_verbatim(self):
        messages = build_messages("How many bars are red?")
        assert "How many bars are red?" in messages[0]["content"][1]["text"]


class TestHelpers:
    def test_first_label_list(self):
        assert first_label(["42"]) == "42"
        assert first_label(["a", "b"]) == "a"

    def test_first_label_scalar_and_empty(self):
        assert first_label("plain") == "plain"
        assert first_label([]) == ""

    def test_ensure_rgb_converts(self):
        image = Image.new("P", (8, 8))
        converted = ensure_rgb(image)
        assert converted.mode == "RGB"

    def test_ensure_rgb_noop(self):
        image = Image.new("RGB", (8, 8))
        assert ensure_rgb(image) is image

    def test_ensure_rgb_none(self):
        assert ensure_rgb(None) is None
