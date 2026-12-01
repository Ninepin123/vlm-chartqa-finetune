"""Model / processor loading with family-specific configuration.

Supports the SmolVLM family (Idefics3 architecture) and the Qwen2-VL /
Qwen2.5-VL family, with automatic dtype selection (bf16 > fp16 > fp32),
optional 4-bit quantization, and optional LoRA adapter attachment.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .config import Config

logger = logging.getLogger(__name__)


def detect_family(model_name: str) -> str:
    """Classify a model id into a processor family ('smolvlm' | 'qwen2vl' | 'other')."""
    name = model_name.lower()
    if "smolvlm" in name or "idefics" in name:
        return "smolvlm"
    if "qwen2" in name or "qwen2.5" in name:
        if "-vl" in name or "vl-" in name or name.endswith("vl"):
            return "qwen2vl"
    return "other"


def configure_processor(processor, cfg: Config):
    """Apply family-specific image settings from the config to a loaded processor."""
    family = detect_family(cfg.model.name)
    image_processor = getattr(processor, "image_processor", None)

    if family == "smolvlm" and image_processor is not None:
        longest_edge = cfg.model.image_longest_edge or 512
        if not cfg.model.do_image_splitting:
            # transformers >= 5 removed `processor.do_image_splitting`: splitting
            # happens automatically when the resized image exceeds the patch size
            # (`image_processor.max_image_size`). Capping `size` at the patch size
            # keeps every chart in a single image patch (memory friendly).
            if hasattr(processor, "do_image_splitting"):
                processor.do_image_splitting = False
            max_size = getattr(image_processor, "max_image_size", None)
            patch_edge = max_size.get("longest_edge") if isinstance(max_size, dict) else None
            if patch_edge is not None and longest_edge > patch_edge:
                logger.info(
                    "Capping image longest edge %d -> %d (patch size) to disable image splitting",
                    longest_edge,
                    patch_edge,
                )
                longest_edge = patch_edge
        image_processor.size = {"longest_edge": longest_edge}
        logger.info(
            "SmolVLM image size set to longest_edge=%d (splitting=%s)",
            longest_edge,
            cfg.model.do_image_splitting,
        )

    elif family == "qwen2vl" and image_processor is not None:
        if cfg.model.min_pixels is not None or cfg.model.max_pixels is not None:
            size = dict(getattr(image_processor, "size", {}) or {})
            if cfg.model.min_pixels is not None:
                size["shortest_edge"] = cfg.model.min_pixels
                if hasattr(image_processor, "min_pixels"):
                    image_processor.min_pixels = cfg.model.min_pixels
            if cfg.model.max_pixels is not None:
                size["longest_edge"] = cfg.model.max_pixels
                if hasattr(image_processor, "max_pixels"):
                    image_processor.max_pixels = cfg.model.max_pixels
            image_processor.size = size
            logger.info("Qwen2-VL image size set to %s", size)

    return processor


def resolve_dtype(cfg: Config):
    """Pick a torch dtype: bf16 if supported, else fp16 on GPU, else fp32 on CPU."""
    import torch

    if cfg.model.dtype != "auto":
        return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
            cfg.model.dtype
        ]
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_model_and_processor(
    cfg: Config,
    adapter_path: str | Path | None = None,
    for_training: bool = False,
):
    """Load the (optionally quantized, optionally LoRA-adapted) model and processor.

    Args:
        cfg: Run configuration (model name, image settings, dtype, quantization).
        adapter_path: Optional path to a saved PEFT adapter (the fine-tuned variant).
        for_training: When True the model is prepared for LoRA training
            (cache disabled, vision tower frozen).

    Returns:
        Tuple ``(model, processor)``.
    """
    from transformers import AutoProcessor

    model_name = cfg.model.name
    processor = AutoProcessor.from_pretrained(model_name)
    configure_processor(processor, cfg)

    dtype = resolve_dtype(cfg)
    load_kwargs: dict = {"dtype": dtype}

    import torch

    if cfg.model.load_in_4bit:
        from transformers import BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("load_in_4bit=True requires CUDA (bitsandbytes)")
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        load_kwargs["device_map"] = {"": 0}
    elif not for_training and torch.cuda.is_available():
        # Inference only: let accelerate place the (possibly large) weights.
        load_kwargs["device_map"] = "auto"
    # For training without quantization we let the HF Trainer place the model.

    model = _from_pretrained(model_name, load_kwargs)

    if adapter_path is not None:
        from peft import PeftModel

        logger.info("Attaching LoRA adapter from %s", adapter_path)
        model = PeftModel.from_pretrained(model, str(adapter_path))
        if not for_training:
            model.eval()

    if for_training:
        model.config.use_cache = False
        freeze_vision_encoder(model)

    logger.info(
        "Loaded %s (%s params, dtype=%s, 4bit=%s, adapter=%s)",
        model_name,
        f"{model.num_parameters():,}",
        dtype,
        cfg.model.load_in_4bit,
        adapter_path,
    )
    return model, processor


def _from_pretrained(model_name: str, load_kwargs: dict):
    """Call the image-text-to-text auto class, preferring SDPA attention."""
    import transformers

    auto_cls = getattr(transformers, "AutoModelForImageTextToText", None)
    if auto_cls is None:  # older transformers
        auto_cls = transformers.AutoModelForVision2Seq
    try:
        return auto_cls.from_pretrained(model_name, attn_implementation="sdpa", **load_kwargs)
    except ValueError as exc:
        logger.warning("SDPA attention unavailable for %s (%s); using the default", model_name, exc)
        return auto_cls.from_pretrained(model_name, **load_kwargs)


def freeze_vision_encoder(model) -> int:
    """Freeze every parameter whose module path belongs to the vision tower."""
    frozen = 0
    for name, param in model.named_parameters():
        lowered = name.lower()
        if "vision" in lowered or "visual" in lowered:
            param.requires_grad_(False)
            frozen += param.numel()
    logger.info("Froze vision encoder: %d parameters", frozen)
    return frozen


def primary_device(model):
    """Best device for inputs fed to ``model``.

    For models dispatched by accelerate (quantized or ``device_map='auto'``)
    the dispatch target is authoritative; otherwise fall back to GPU/CPU.
    """
    import torch

    device_map = getattr(model, "hf_device_map", None)
    if device_map:
        for value in device_map.values():
            target = torch.device(value if not isinstance(value, int) else f"cuda:{value}")
            if target.type in ("cuda", "xpu", "mps"):
                return target
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def move_to_device(model, device):
    """Move a model to ``device`` unless accelerate already dispatched it."""
    if getattr(model, "hf_device_map", None):
        return model  # dispatched models must not be moved manually
    return model.to(device)
