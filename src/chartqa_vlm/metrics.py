"""Relaxed accuracy metric for ChartQA (pure Python, no heavy imports).

The ChartQA benchmark scores an answer as correct when it either matches the
reference exactly after light normalization, or is within a small relative
tolerance when both answers are numeric. This mirrors the evaluation script
of the original paper (tolerance of 5%).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

DEFAULT_TOLERANCE = 0.05


def normalize_answer(text: str | None) -> str:
    """Normalize an answer string for comparison.

    Steps: strip whitespace, lowercase, drop one trailing period, remove
    ``%`` / ``$`` signs and comma thousands separators, collapse whitespace.
    """
    if text is None:
        return ""
    result = str(text).strip().lower()
    if result.endswith("."):
        result = result[:-1]
    for token in ("%", "$", ","):
        result = result.replace(token, "")
    return " ".join(result.split())


def _to_float(text: str) -> float | None:
    """Parse a normalized string as a finite float, or return ``None``."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def relaxed_match(pred: str | None, target: str | None, tol: float = DEFAULT_TOLERANCE) -> bool:
    """Return True when ``pred`` is accepted as correct for ``target``.

    Numeric answers are compared with a relative tolerance ``tol`` (the
    target being zero requires an exactly-zero prediction). Non-numeric
    answers must match exactly after normalization.
    """
    pred_norm = normalize_answer(pred)
    target_norm = normalize_answer(target)
    pred_num = _to_float(pred_norm)
    target_num = _to_float(target_norm)
    if pred_num is not None and target_num is not None:
        if target_num == 0:
            return pred_num == 0
        return abs(pred_num - target_num) / abs(target_num) <= tol
    return pred_norm == target_norm


def relaxed_accuracy(
    preds: Sequence[str | None], targets: Sequence[str | None], tol: float = DEFAULT_TOLERANCE
) -> float:
    """Fraction of predictions that pass ``relaxed_match`` (0.0 when empty)."""
    if len(preds) == 0:
        return 0.0
    hits = sum(1 for p, t in zip(preds, targets, strict=True) if relaxed_match(p, t, tol))
    return hits / len(preds)


def accuracy_over_indices(
    preds: Sequence[str | None],
    targets: Sequence[str | None],
    indices: Iterable[int],
    tol: float = DEFAULT_TOLERANCE,
) -> float:
    """Relaxed accuracy restricted to the given indices."""
    idx = list(indices)
    if not idx:
        return 0.0
    return relaxed_accuracy([preds[i] for i in idx], [targets[i] for i in idx], tol)


def summarize(
    preds: Sequence[str | None],
    targets: Sequence[str | None],
    human_flags: Sequence[int] | None = None,
    tol: float = DEFAULT_TOLERANCE,
) -> dict:
    """Overall relaxed accuracy plus a breakdown by question origin.

    ``human_flags`` follows ChartQA's ``human_or_machine`` column:
    0 = human-written question, 1 = machine-generated (augmented) question.
    """
    result = {
        "n": len(preds),
        "relaxed_accuracy": relaxed_accuracy(preds, targets, tol),
    }
    if human_flags is not None:
        human_idx = [i for i, flag in enumerate(human_flags) if int(flag) == 0]
        aug_idx = [i for i, flag in enumerate(human_flags) if int(flag) == 1]
        result["human"] = {
            "n": len(human_idx),
            "relaxed_accuracy": accuracy_over_indices(preds, targets, human_idx, tol),
        }
        result["augmented"] = {
            "n": len(aug_idx),
            "relaxed_accuracy": accuracy_over_indices(preds, targets, aug_idx, tol),
        }
    return result
