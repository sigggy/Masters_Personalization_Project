from __future__ import annotations

import os
from typing import Sequence, Tuple

import logging
import torch
from peft import LoraConfig, PeftModelForCausalLM, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if value is None:
        raise RuntimeError(f"{name} must be set. See env.example for required keys.")
    return value


def _resolve_dtype(raw_dtype: str) -> torch.dtype:
    requested = raw_dtype.lower()
    if requested == "bfloat16":
        return torch.bfloat16
    if requested in {"float32", "fp32"}:
        return torch.float32
    if requested in {"float16", "fp16"}:
        return torch.float16
    raise ValueError(f"Unsupported LORA_DTYPE value: {requested}")


def _parse_target_modules(raw_targets: str) -> Sequence[str]:
    modules = [item.strip() for item in raw_targets.split(",") if item.strip()]
    if not modules:
        raise ValueError("LORA_TARGET_MODULES must contain at least one module name.")
    return modules


def _build_lora_config() -> LoraConfig:
    target_modules = _parse_target_modules(_require_env("LORA_TARGET_MODULES"))

    return LoraConfig(
        r=int(_require_env("LORA_R")),
        lora_alpha=int(_require_env("LORA_ALPHA")),
        lora_dropout=float(_require_env("LORA_DROPOUT")),
        target_modules=list(target_modules),
        task_type="CAUSAL_LM",
    )


def load_model() -> Tuple[PreTrainedTokenizerBase, PeftModelForCausalLM]:
    """
    Loads the base model + tokenizer and wraps it with an empty LoRA adapter.
    """
    model_name = _require_env("LORA_MODEL_NAME")
    torch_dtype = _resolve_dtype(_require_env("LORA_DTYPE"))


    logger.info("Loading base model %s with dtype %s", model_name, torch_dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, padding_side="left"
    )
    # Many chat models do not ship a padding token. Reuse EOS to keep generation happy.
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise RuntimeError("Tokenizer must define pad_token_id (or eos_token as pad).")

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch_dtype,
        device_map="cuda",
        trust_remote_code=True,
    )

    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled on base model")
    else:
        logger.warning("Gradient checkpointing not available for this model")

    lora_cfg = _build_lora_config()
    model: PeftModelForCausalLM = get_peft_model(base_model, lora_cfg)
    model.train()
    model.config.use_cache = False

    total_params = sum(p.numel() for p in base_model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(
        "Model %s loaded: total_params=%s (%.2fB), trainable_params=%s (%.4fB)",
        model_name,
        f"{total_params:,}",
        total_params / 1e9,
        f"{trainable_params:,}",
        trainable_params / 1e9,
    )

    attn_impl = getattr(base_model.config, "_attn_implementation", "unknown")
    logger.info("Attention implementation: %s", attn_impl)

    return tokenizer, model
