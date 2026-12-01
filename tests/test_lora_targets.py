"""Unit tests for LoRA target-module selection using a mock module tree.

The mock mirrors the module naming of the supported families (SmolVLM /
Idefics3 `text_model` + `vision_model`, Qwen2-VL `language_model` + `visual`)
so the vision-exclusion logic can be tested without loading any weights.
"""

import torch.nn as nn

from chartqa_vlm.config import DataConfig, TrainConfig
from chartqa_vlm.train import build_lora_target_modules, estimate_total_steps


def _mock_vlm() -> nn.Module:
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.ModuleDict(
                {"q_proj": nn.Linear(4, 4), "k_proj": nn.Linear(4, 4),
                 "v_proj": nn.Linear(4, 4), "o_proj": nn.Linear(4, 4)}
            )
            self.mlp = nn.ModuleDict(
                {"gate_proj": nn.Linear(4, 4), "up_proj": nn.Linear(4, 4),
                 "down_proj": nn.Linear(4, 4)}
            )

    class Tower(nn.Module):
        def __init__(self, n_layers):
            super().__init__()
            self.layers = nn.ModuleList([Layer() for _ in range(n_layers)])

    class VLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.text_model = Tower(2)
            self.model.vision_model = nn.Module()
            self.model.vision_model.blocks = nn.ModuleList(
                [nn.ModuleDict({"q_proj": nn.Linear(4, 4), "up_proj": nn.Linear(4, 4)})
                 for _ in range(2)]
            )
            self.model.language_model = Tower(2)
            self.model.visual = nn.Module()
            self.model.visual.blocks = nn.ModuleList(
                [nn.ModuleDict({"qkv": nn.Linear(4, 4), "up_proj": nn.Linear(4, 4)})
                 for _ in range(2)]
            )
            self.lm_head = nn.Linear(4, 4)

    return VLM()


class TestBuildLoraTargetModules:
    def test_language_projections_included(self):
        targets = build_lora_target_modules(_mock_vlm())
        assert "model.text_model.layers.0.self_attn.q_proj" in targets
        assert "model.language_model.layers.1.mlp.down_proj" in targets

    def test_vision_modules_excluded(self):
        targets = build_lora_target_modules(_mock_vlm())
        for name in targets:
            assert "vision" not in name.lower()
            assert "visual" not in name.lower()

    def test_non_projection_modules_ignored(self):
        targets = build_lora_target_modules(_mock_vlm())
        assert "lm_head" not in targets
        assert all(any(p in name for p in ("q_proj", "k_proj", "v_proj", "o_proj",
                                           "gate_proj", "up_proj", "down_proj"))
                   for name in targets)

    def test_expected_count(self):
        # 2 towers x 2 layers x 7 projections = 28 language targets.
        targets = build_lora_target_modules(_mock_vlm())
        assert len(targets) == 28


class TestEstimateTotalSteps:
    def test_max_steps_wins(self):
        train = TrainConfig(max_steps=10, num_train_epochs=None, per_device_train_batch_size=2,
                            gradient_accumulation_steps=2)
        from chartqa_vlm.config import Config
        cfg = Config(run_name="x", train=train, data=DataConfig())
        assert estimate_total_steps(cfg, 64) == 10

    def test_epoch_estimate(self):
        train = TrainConfig(max_steps=None, num_train_epochs=1, per_device_train_batch_size=4,
                            gradient_accumulation_steps=4)
        from chartqa_vlm.config import Config
        cfg = Config(run_name="x", train=train, data=DataConfig())
        # 8000 examples / (4*4) = 500 steps
        assert estimate_total_steps(cfg, 8000) == 500
        # rounding up: 63 examples / 16 -> 4 steps
        assert estimate_total_steps(cfg, 63) == 4
