"""End-to-end orchestrator: data -> eval base -> train -> eval finetuned -> report.

Steps whose outputs already exist are skipped unless ``--force`` is given, so
the pipeline can be re-run after an interruption and only executes what is
missing. Use ``--steps`` to run a subset.
"""

from __future__ import annotations

import argparse
import logging
import sys

from . import setup_logging
from .config import Config, load_config

logger = logging.getLogger(__name__)

STEPS = ["data", "eval_base", "train", "eval_finetuned", "report"]


def step_data(cfg: Config, force: bool = False) -> bool:
    """Load + validate the splits and write a small data summary JSON."""
    from .data import load_splits, write_data_summary

    summary_path = cfg.reports_dir / "data_summary.json"
    if summary_path.exists() and not force:
        logger.info("[data] %s already exists - skipping (use --force to redo)", summary_path)
        return False
    splits = load_splits(cfg)
    write_data_summary(splits, summary_path)
    logger.info("[data] splits validated, summary written to %s", summary_path)
    return True


def step_eval_base(cfg: Config, force: bool = False, limit: int | None = None) -> bool:
    """Evaluate the pretrained (base) model on the test subsample."""
    from .evaluate import run_evaluation

    metrics_path = cfg.reports_dir / "metrics_base.json"
    if metrics_path.exists() and not force:
        logger.info("[eval_base] %s already exists - skipping", metrics_path)
        return False
    run_evaluation(cfg, variant="base", limit=limit)
    return True


def step_train(cfg: Config, force: bool = False, push_to_hub: str | None = None) -> bool:
    """LoRA fine-tune and save the adapter under ``outputs/<run>/adapter``."""
    from .train import run_training

    marker = cfg.output_dir / "adapter" / "adapter_config.json"
    if marker.exists() and not force:
        logger.info("[train] %s already exists - skipping", marker)
        return False
    run_training(cfg, push_to_hub=push_to_hub)
    return True


def step_eval_finetuned(cfg: Config, force: bool = False, limit: int | None = None) -> bool:
    """Evaluate the fine-tuned (adapter) model on the test subsample."""
    from .evaluate import run_evaluation

    metrics_path = cfg.reports_dir / "metrics_finetuned.json"
    if metrics_path.exists() and not force:
        logger.info("[eval_finetuned] %s already exists - skipping", metrics_path)
        return False
    run_evaluation(cfg, variant="finetuned", limit=limit)
    return True


def step_report(cfg: Config, force: bool = False) -> bool:
    """Regenerate results.md and the comparison plots (always cheap)."""
    from .report import run_report

    run_report(cfg)
    return True


def run_pipeline(cfg: Config, steps: list[str] | None = None, force: bool = False,
                 limit: int | None = None, push_to_hub: str | None = None) -> None:
    """Run the requested pipeline steps in order, skipping completed ones."""
    selected = steps or STEPS
    unknown = [s for s in selected if s not in STEPS]
    if unknown:
        raise ValueError(f"Unknown step(s) {unknown}; available steps: {STEPS}")

    runner = {
        "data": lambda: step_data(cfg, force),
        "eval_base": lambda: step_eval_base(cfg, force, limit),
        "train": lambda: step_train(cfg, force, push_to_hub),
        "eval_finetuned": lambda: step_eval_finetuned(cfg, force, limit),
        "report": lambda: step_report(cfg, force),
    }
    for step in selected:
        logger.info("=== step: %s ===", step)
        runner[step]()

    logger.info(
        "Pipeline finished. Small artifacts: %s | large artifacts: %s",
        cfg.reports_dir,
        cfg.output_dir,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI: ``python -m chartqa_vlm.pipeline --config configs/smoke.yaml``."""
    parser = argparse.ArgumentParser(description="Run the full ChartQA fine-tuning pipeline")
    parser.add_argument("--config", required=True, help="Path to a YAML config file")
    parser.add_argument("--steps", default=None, help=f"Comma-separated subset of {STEPS}")
    parser.add_argument(
        "--force", action="store_true", help="Re-run steps whose outputs already exist"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional cap on evaluated test examples"
    )
    parser.add_argument(
        "--push-to-hub",
        metavar="REPO_ID",
        default=None,
        help="Optionally push the trained adapter to the HF Hub (uses HF_TOKEN)",
    )
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    steps = [s.strip() for s in args.steps.split(",")] if args.steps else None
    try:
        run_pipeline(
            cfg, steps=steps, force=args.force, limit=args.limit, push_to_hub=args.push_to_hub
        )
    except Exception:
        logger.exception("Pipeline failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
