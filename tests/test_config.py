"""Config loading tests: every shipped YAML must load and validate."""

from pathlib import Path

import pytest
import yaml

from chartqa_vlm.config import Config, config_from_dict, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

SHIPPED_CONFIGS = sorted(CONFIG_DIR.glob("*.yaml"))


def test_configs_exist():
    assert {path.name for path in SHIPPED_CONFIGS} >= {"smoke.yaml", "local.yaml", "kaggle.yaml"}


@pytest.mark.parametrize("path", SHIPPED_CONFIGS, ids=lambda p: p.name)
class TestShippedConfigs:
    def test_loads(self, path):
        cfg = load_config(path)
        assert isinstance(cfg, Config)
        assert cfg.run_name
        assert cfg.seed > 0

    def test_expected_run_names(self, path):
        expected = {
            "smoke.yaml": "smoke",
            "local.yaml": "local-smolvlm-500m",
            "kaggle.yaml": "kaggle-qwen2-vl-2b",
        }
        assert load_config(path).run_name == expected[path.name]

    def test_model_name_matches_file(self, path):
        cfg = load_config(path)
        expected = {
            "smoke.yaml": "HuggingFaceTB/SmolVLM-256M-Instruct",
            "local.yaml": "HuggingFaceTB/SmolVLM-500M-Instruct",
            "kaggle.yaml": "Qwen/Qwen2-VL-2B-Instruct",
        }
        assert cfg.model.name == expected[path.name]

    def test_kaggle_pixel_settings(self, path):
        if path.name != "kaggle.yaml":
            pytest.skip("kaggle-only assertion")
        cfg = load_config(path)
        assert cfg.model.min_pixels == 200704
        assert cfg.model.max_pixels == 501760
        assert cfg.model.load_in_4bit is True

    def test_exactly_one_schedule_setting(self, path):
        train = load_config(path).train
        assert (train.max_steps is None) != (train.num_train_epochs is None)


class TestValidation:
    def _base(self) -> dict:
        with open(CONFIG_DIR / "smoke.yaml", encoding="utf-8") as fh:
            return yaml.safe_load(fh)

    def test_unknown_top_level_key_raises(self):
        data = self._base()
        data["tran"] = {}
        with pytest.raises(ValueError, match="top-level"):
            config_from_dict(data)

    def test_unknown_section_key_raises(self):
        data = self._base()
        data["train"]["lora_rank"] = 8
        with pytest.raises(ValueError, match="train"):
            config_from_dict(data)

    def test_unknown_model_key_raises(self):
        data = self._base()
        data["model"]["vision_size"] = 512
        with pytest.raises(ValueError, match="model"):
            config_from_dict(data)

    def test_missing_run_name_raises(self):
        data = self._base()
        del data["run_name"]
        with pytest.raises(ValueError, match="run_name"):
            config_from_dict(data)

    def test_both_schedule_settings_raises(self):
        data = self._base()
        data["train"]["num_train_epochs"] = 1
        with pytest.raises(ValueError, match="exactly one"):
            config_from_dict(data)

    def test_neither_schedule_setting_raises(self):
        data = self._base()
        data["train"]["max_steps"] = None
        with pytest.raises(ValueError, match="exactly one"):
            config_from_dict(data)

    def test_bad_report_to_raises(self):
        data = self._base()
        data["report_to"] = "mlflow"
        with pytest.raises(ValueError, match="report_to"):
            config_from_dict(data)

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config(CONFIG_DIR / "does-not-exist.yaml")

    def test_defaults_applied(self):
        cfg = config_from_dict(self._base())
        assert cfg.train.weight_decay == 0.0
        assert cfg.eval.max_new_tokens == 16
