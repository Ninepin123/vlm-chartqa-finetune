"""Generate the human-readable report: results.md + comparison plots.

Reads the metrics JSON files and prediction JSONL files produced by the
evaluate step, plus the training artifacts (log history, summary), and
writes:

* ``results.md`` - accuracy table, training summary, artifact links
* ``accuracy_comparison.png`` - bar chart base vs fine-tuned
* ``examples.png`` - test charts with question / target / both predictions
"""

from __future__ import annotations

import argparse
import json
import logging
import textwrap
from pathlib import Path

from . import setup_logging
from .config import Config, load_config
from .data import load_split

logger = logging.getLogger(__name__)

EXAMPLE_COUNT = 6
EXAMPLE_COLUMNS = 3


def _load_json(path: Path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.2f}%"


def render_results_md(cfg: Config, base_metrics, finetuned_metrics, train_summary) -> str:
    """Render the ``results.md`` markdown body."""
    lines: list[str] = []
    lines.append(f"# Results: {cfg.run_name}")
    lines.append("")
    lines.append(f"- Model: `{cfg.model.name}`")
    n_test = (finetuned_metrics or base_metrics or {}).get("n", "n/a")
    lines.append(f"- Dataset: `{cfg.data.dataset_name}` (test n={n_test})")
    lines.append("")
    lines.append("## Relaxed accuracy")
    lines.append("")
    lines.append("| Variant | Overall | Human subset | Augmented subset | n |")
    lines.append("|---|---|---|---|---|")
    for label, metrics in (("base", base_metrics), ("finetuned", finetuned_metrics)):
        if metrics is None:
            lines.append(f"| {label} | _not evaluated | | | |")
            continue
        lines.append(
            f"| {label} | {_pct(metrics['relaxed_accuracy'])} "
            f"| {_pct(metrics['human']['relaxed_accuracy'])} "
            f"| {_pct(metrics['augmented']['relaxed_accuracy'])} "
            f"| {metrics['n']} |"
        )
    lines.append("")
    if base_metrics and finetuned_metrics:
        delta = finetuned_metrics["relaxed_accuracy"] - base_metrics["relaxed_accuracy"]
        lines.append(
            f"Fine-tuning changed overall relaxed accuracy by **{delta * 100:+.2f} points**."
        )
        lines.append("")

    lines.append("![Accuracy comparison](accuracy_comparison.png)")
    lines.append("")

    if train_summary is not None:
        lines.append("## Training summary")
        lines.append("")
        hyper = train_summary.get("hyperparameters", {})
        trainable_pct = train_summary.get("trainable_parameters_pct")
        peak = train_summary.get("peak_gpu_memory_gib")
        lines.append(f"- LoRA adapters: {train_summary.get('lora_target_modules', 'n/a')} modules, "
                     f"r={hyper.get('lora_r')}, alpha={hyper.get('lora_alpha')}, "
                     f"dropout={hyper.get('lora_dropout')}")
        if trainable_pct is not None:
            n_trainable = train_summary.get("trainable_parameters", 0)
            n_total = train_summary.get("total_parameters", 0)
            lines.append(
                f"- Trainable parameters: {n_trainable:,} ({trainable_pct:.2f}% of {n_total:,})"
            )
        else:
            lines.append("- Trainable parameters: n/a")
        steps = train_summary.get("global_step")
        schedule = (f"{hyper.get('num_train_epochs')} epoch(s)"
                    if hyper.get("max_steps") in (None, 0) else f"{hyper.get('max_steps')} steps")
        lines.append(f"- Schedule: {schedule} (ran {steps} optimizer steps), "
                     f"lr={hyper.get('learning_rate')} ({hyper.get('lr_scheduler_type')}), "
                     f"batch={hyper.get('per_device_train_batch_size')}"
                     f"x{hyper.get('gradient_accumulation_steps')}")
        lines.append(f"- Runtime: {train_summary.get('runtime_seconds', 0):,.0f} s, "
                     f"peak GPU memory: {peak if peak is not None else 'n/a'} GiB")
        lines.append("")
        lines.append("![Loss curve](loss_curve.png)")
        lines.append("")

    lines.append("## Qualitative examples")
    lines.append("")
    lines.append("![Examples](examples.png)")
    lines.append("")
    lines.append("_Each chart title shows the question, the target answer, and both "
                 "predictions; the first examples are ones the fine-tuned model "
                 "fixed relative to the base model._")
    lines.append("")
    return "\n".join(lines)


def plot_accuracy_comparison(metrics_by_variant: dict, path: Path) -> Path | None:
    """Grouped bar chart of relaxed accuracy (overall / human / augmented)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from .plotstyle import INK, SERIES_COLORS, style_axes

    variants = [name for name, metrics in metrics_by_variant.items() if metrics]
    if not variants:
        return None
    groups = ["relaxed_accuracy", "human", "augmented"]
    group_labels = ["Overall", "Human", "Augmented"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(groups))
    # Thin bars with a surface gap between neighbours in each group.
    width = 0.32 * (2 / max(1, len(variants)))
    for i, variant in enumerate(variants):
        metrics = metrics_by_variant[variant]
        values = [
            metrics["relaxed_accuracy"],
            metrics["human"]["relaxed_accuracy"],
            metrics["augmented"]["relaxed_accuracy"],
        ]
        ax.bar(
            x + (i - (len(variants) - 1) / 2) * (width + 0.04),
            values,
            width,
            color=SERIES_COLORS[i % len(SERIES_COLORS)],
            edgecolor="white",
            linewidth=1,
            label=variant,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels)
    ax.set_ylabel("relaxed accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("ChartQA relaxed accuracy: base vs fine-tuned")
    ax.legend(frameon=False, labelcolor=INK)
    style_axes(ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def select_examples(
    base_records: list[dict], finetuned_records: list[dict], count: int = EXAMPLE_COUNT
) -> list[dict]:
    """Pick prediction rows to visualize: fine-tuned-fixed first, then correct."""
    by_index = {rec["index"]: rec for rec in finetuned_records}
    merged: list[dict] = []
    for base in base_records:
        fine = by_index.get(base["index"])
        if fine is None:
            continue
        merged.append(
            {
                **base,
                "base_pred": base["pred"],
                "ft_pred": fine["pred"],
                "ft_correct": fine["correct"],
            }
        )
    fixed = [m for m in merged if m["ft_correct"] and not m["correct"]]
    ft_ok = [m for m in merged if m["ft_correct"] and m["correct"]]
    others = [m for m in merged if not m["ft_correct"]]
    chosen = (fixed + ft_ok + others)[:count]
    return chosen


def plot_examples(cfg: Config, examples: list[dict], path: Path) -> Path | None:
    """Grid of test charts titled with question, target and both predictions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plotstyle import INK

    if not examples:
        return None
    dataset = load_split(cfg, "test")
    n_rows = -(-len(examples) // EXAMPLE_COLUMNS)  # ceil
    # Constrained layout reserves room for the multi-line titles so they never
    # overlap the chart above or get clipped at the top of the figure.
    fig, axes = plt.subplots(
        n_rows,
        EXAMPLE_COLUMNS,
        figsize=(6.2 * EXAMPLE_COLUMNS, 5.6 * n_rows),
        squeeze=False,
        layout="constrained",
    )
    for slot, ax_row in enumerate(axes):
        for col, ax in enumerate(ax_row):
            idx = slot * EXAMPLE_COLUMNS + col
            ax.axis("off")
            if idx >= len(examples):
                continue
            example = examples[idx]
            row = dataset[int(example["index"])]
            ax.imshow(row["image"].convert("RGB"))
            ax.axis("on")
            ax.set_xticks([])
            ax.set_yticks([])
            question = "\n".join(textwrap.wrap(example["query"], width=58))
            base_mark = "OK" if example["correct"] else "X"
            ft_mark = "OK" if example["ft_correct"] else "X"
            title = (
                f"{question}\n"
                f"target: {example['target']}\n"
                f"base:   [{base_mark}] {example['base_pred']}\n"
                f"FT:     [{ft_mark}] {example['ft_pred']}"
            )
            ax.set_title(title, fontsize=9, loc="left", color=INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def _readme_results_block(cfg: Config, base_metrics, finetuned_metrics) -> str:
    """Markdown block injected into the README's `## 實驗結果` section."""
    lines = [f"設定檔 `{cfg.run_name}`（模型 `{cfg.model.name}`，測試子樣本 "
             f"{(finetuned_metrics or base_metrics or {}).get('n', 'n/a')} 筆）：", ""]
    lines.append("| 變體 | Relaxed Accuracy（全部） | 人工出題 | 機器增強 |")
    lines.append("|---|---|---|---|")
    for label, metrics in (("base", base_metrics), ("finetuned", finetuned_metrics)):
        if metrics is None:
            continue
        lines.append(
            f"| {label} | {_pct(metrics['relaxed_accuracy'])} "
            f"| {_pct(metrics['human']['relaxed_accuracy'])} "
            f"| {_pct(metrics['augmented']['relaxed_accuracy'])} |"
        )
    if base_metrics and finetuned_metrics:
        delta = (finetuned_metrics["relaxed_accuracy"] - base_metrics["relaxed_accuracy"]) * 100
        lines.append("")
        lines.append(f"微調後整體準確率變化：**{delta:+.2f} 個百分點**。")
    lines.append("")
    link = f"`reports/{cfg.run_name}/results.md`"
    lines.append(f"詳細內容與圖表見 {link}。")
    return "\n".join(lines)


RESULTS_START = "<!-- RESULTS:START -->"
RESULTS_END = "<!-- RESULTS:END -->"
RESULTS_PLACEHOLDER = "<!-- RESULTS -->"


def inject_results_block(text: str, block: str) -> str | None:
    """Return ``text`` with ``block`` placed between the results markers.

    Only the auto-generated table between ``<!-- RESULTS:START -->`` and
    ``<!-- RESULTS:END -->`` is replaced, so hand-written analysis elsewhere in
    the section survives re-runs. A bare ``<!-- RESULTS -->`` placeholder is
    expanded into the marker pair. Returns ``None`` when neither is present.
    """
    wrapped = f"{RESULTS_START}\n{block}\n{RESULTS_END}"
    if RESULTS_START in text and RESULTS_END in text:
        head, _, rest = text.partition(RESULTS_START)
        _, _, tail = rest.partition(RESULTS_END)
        return head + wrapped + tail
    if RESULTS_PLACEHOLDER in text:
        return text.replace(RESULTS_PLACEHOLDER, wrapped, 1)
    return None


def update_readme(cfg: Config, base_metrics, finetuned_metrics) -> None:
    """Refresh the auto-generated results table in the README.

    Idempotent: only the block between the results markers is rewritten, so
    re-running the report updates the numbers without touching the rest.
    """
    readme = Path("README.md")
    if not readme.exists():
        return
    if base_metrics is None and finetuned_metrics is None:
        return  # nothing measured yet - leave the placeholder untouched
    text = readme.read_text(encoding="utf-8")
    block = _readme_results_block(cfg, base_metrics, finetuned_metrics)
    updated = inject_results_block(text, block)
    if updated is None:
        logger.info("README.md has no results markers; leaving it unchanged")
        return
    readme.write_text(updated, encoding="utf-8")
    logger.info("Updated README.md results block")


def run_report(cfg: Config) -> Path:
    """Generate all report artifacts for the run; returns the results.md path."""
    reports_dir = cfg.reports_dir
    base_metrics = _load_json(reports_dir / "metrics_base.json")
    finetuned_metrics = _load_json(reports_dir / "metrics_finetuned.json")
    train_summary = _load_json(reports_dir / "train_summary.json")

    plot_accuracy_comparison(
        {"base": base_metrics, "finetuned": finetuned_metrics},
        reports_dir / "accuracy_comparison.png",
    )

    # The training step normally writes the loss curve; regenerate it here when
    # missing so results.md never links to a non-existent image.
    loss_curve = reports_dir / "loss_curve.png"
    log_history = _load_json(reports_dir / "log_history.json")
    if not loss_curve.exists() and isinstance(log_history, list) and log_history:
        from .train import plot_loss_curve

        plot_loss_curve(log_history, loss_curve)

    base_records = _load_jsonl(cfg.output_dir / "predictions_base.jsonl")
    finetuned_records = _load_jsonl(cfg.output_dir / "predictions_finetuned.jsonl")
    examples = select_examples(base_records, finetuned_records)
    if examples:
        plot_examples(cfg, examples, reports_dir / "examples.png")

    md_path = reports_dir / "results.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_results_md(cfg, base_metrics, finetuned_metrics, train_summary))
    update_readme(cfg, base_metrics, finetuned_metrics)
    logger.info("Wrote report artifacts to %s", reports_dir)
    return md_path


def main(argv: list[str] | None = None) -> None:
    """CLI: ``python -m chartqa_vlm.report --config configs/smoke.yaml``."""
    parser = argparse.ArgumentParser(description="Generate results.md and comparison plots")
    parser.add_argument("--config", required=True, help="Path to a YAML config file")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    run_report(cfg)


if __name__ == "__main__":
    main()
