"""chartqa_vlm: LoRA fine-tuning and evaluation of small VLMs on ChartQA."""

from __future__ import annotations

import logging

__version__ = "0.1.0"

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging with a concise format (idempotent)."""
    logging.basicConfig(level=level, format=LOG_FORMAT, force=True)
    # Silence the noisiest third-party loggers unless we are debugging.
    for name in ("PIL", "urllib3", "filelock"):
        logging.getLogger(name).setLevel(logging.WARNING)
