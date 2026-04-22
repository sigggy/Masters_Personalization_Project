from __future__ import annotations

import gc
import io
import logging
import time
import os
import math
import re
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, cast

import torch
from dotenv import load_dotenv
from fastapi import HTTPException
from transformers import BatchEncoding, PreTrainedTokenizerBase, StoppingCriteria, StoppingCriteriaList

import utils
from lora_utils import extract_adapter_state, load_adapter_state
from model_loader import load_model
from pydantic_schemas import (
    AdapterCheckpointRequest,
    AdapterCheckpointResponse,
    AdapterInitRequest,
    AdapterInitResponse,
    BakeLoraScaleRequest,
    BakeLoraScaleResponse,
    AdapterClearRequest,
    AdapterClearResponse,
    AdapterReloadRequest,
    AdapterReloadResponse,
    GenerateBatchRequest,
    GenerateBatchResponse,
    GenerateBatchResult,
    GenerateRequest,
    GenerateResponse,
    TokenUsage,
    SetLoraScaleRequest,
    SetLoraScaleResponse,
    TrainStepRequest,
    TrainStepResponse,
    WorkerConfigResponse,
)

# Global state placeholders (concrete values are set after model load)
ACTIVE_ADAPTER_ID: Optional[str] = None
OPTIMIZER: Optional[torch.optim.Optimizer] = None
BASE_ADAPTER_STATE: Dict[str, Any]

load_dotenv(dotenv_path=".env")
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

tokenizer: PreTrainedTokenizerBase
tokenizer, model = load_model()
if tokenizer.pad_token_id is None:
    # Should be guaranteed by load_model, but guard for type-checkers.
    raise RuntimeError("tokenizer.pad_token_id is not set.")
PAD_TOKEN_ID: int = cast(int, tokenizer.pad_token_id)
MODEL_DEVICE = next(model.parameters()).device
LEARNING_RATE = float(os.getenv("LORA_LR", "1e-4"))
MAX_NEW_TOKENS = int(os.getenv("LORA_MAX_NEW_TOKENS", "64"))
TEMPERATURE = float(os.getenv("LORA_TEMPERATURE", "0.7"))
TOP_P = float(os.getenv("LORA_TOP_P", "0.9"))
DO_SAMPLE = os.getenv("LORA_DO_SAMPLE", "true").lower() not in {"0", "false", "no"}
MAX_GENERATION_ATTEMPTS = int(os.getenv("MAX_GENERATION_TIMES", "2"))
GENERATE_FAIL_LOG_PATH = os.getenv("GENERATE_FAIL_LOG_PATH")
MEMORY_THRESHOLD_GB = float(os.getenv("MEMORY_THRESHOLD_GB", "34.0"))
DEFAULT_CHECKPOINT_ROOT_DIR = Path.home() / ".sn_personalization" / "lora_worker_checkpoints"
CHECKPOINT_ROOT_DIR = Path(
    os.getenv("LORA_CHECKPOINT_DIR", str(DEFAULT_CHECKPOINT_ROOT_DIR))
).expanduser()
CURRENT_LORA_SCALE = 1.0
_SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9_.-]")
_LORA_BASE_SCALING: Dict[int, float] = {}

EXPOSED_ENV_KEYS = [
    "MEMORY_THRESHOLD_GB",
    "CUDA_VISIBLE_DEVICES",
    "HOST",
    "PORT",
    "LORA_MODEL_NAME",
    "LORA_R",
    "LORA_ALPHA",
    "LORA_DROPOUT",
    "LORA_TARGET_MODULES",
    "LORA_DTYPE",
    "LORA_LR",
    "LORA_MAX_NEW_TOKENS",
    "LORA_TEMPERATURE",
    "LORA_TOP_P",
    "LORA_DO_SAMPLE",
    "MAX_GENERATION_TIMES",
    "MEMORY_THRESHOLD_GB",
    "LORA_CHECKPOINT_DIR",
]


def _fresh_optimizer() -> torch.optim.Optimizer:
    # Only the LoRA layers require gradients, so filter parameters to keep memory low.
    params: list[torch.nn.parameter.Parameter] = []
    for param in model.parameters():
        if param.requires_grad:
            params.append(param)
    return torch.optim.AdamW(params, lr=LEARNING_RATE)


def _prepare_generation_inputs(prompt: str):
    encoded = cast(
        BatchEncoding,
        tokenizer(prompt, return_tensors="pt"),
    )
    return encoded.to(MODEL_DEVICE)


def _prepare_generation_batch_inputs(prompts: Sequence[str]) -> BatchEncoding:
    if not prompts:
        raise RuntimeError("Batch generation requires at least one prompt.")
    encoded = cast(
        BatchEncoding,
        tokenizer(list(prompts), return_tensors="pt", padding=True),
    )
    return cast(BatchEncoding, encoded.to(MODEL_DEVICE))


def _get_gc_state() -> Optional[bool]:
    for obj in (model, getattr(model, "base_model", None), getattr(model, "model", None)):
        if obj is None:
            continue
        state = getattr(obj, "is_gradient_checkpointing", None)
        if isinstance(state, bool):
            return state
    return None


def _get_gc_controller():
    for obj in (model, getattr(model, "base_model", None), getattr(model, "model", None)):
        if obj is None:
            continue
        if hasattr(obj, "gradient_checkpointing_disable") or hasattr(
            obj, "gradient_checkpointing_enable"
        ):
            return obj
    return None


def _apply_generate_performance_settings() -> dict[str, Optional[bool]]:
    prev_use_cache = None
    if hasattr(model, "config"):
        prev_use_cache = getattr(model.config, "use_cache", None)
        if prev_use_cache is not None:
            model.config.use_cache = True

    prev_gc = _get_gc_state()
    if prev_gc is not None:
        controller = _get_gc_controller()
        if controller is not None and hasattr(controller, "gradient_checkpointing_disable"):
            controller.gradient_checkpointing_disable()

    return {"use_cache": prev_use_cache, "grad_checkpointing": prev_gc}


def _restore_generate_performance_settings(state: dict[str, Optional[bool]]) -> None:
    if hasattr(model, "config") and state.get("use_cache") is not None:
        model.config.use_cache = bool(state["use_cache"])

    prev_gc = state.get("grad_checkpointing")
    if prev_gc is None:
        return
    controller = _get_gc_controller()
    if controller is None:
        return
    if prev_gc and hasattr(controller, "gradient_checkpointing_enable"):
        controller.gradient_checkpointing_enable()
    elif not prev_gc and hasattr(controller, "gradient_checkpointing_disable"):
        controller.gradient_checkpointing_disable()

class _CancelOnEvent(StoppingCriteria):
    def __init__(self, event: threading.Event):
        self._event = event

    def __call__(self, input_ids, scores, **kwargs):  # type: ignore[override]
        return self._event.is_set()


def _build_stopping_criteria(
    cancel_event: Optional[threading.Event],
) -> Optional[StoppingCriteriaList]:
    if cancel_event is None:
        return None
    return StoppingCriteriaList([_CancelOnEvent(cancel_event)])


def _generate_text_with_inputs(
    generation_inputs: BatchEncoding,
    use_adapter: bool = True,
    *,
    deterministic: bool = False,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[str, int]:
    input_len = generation_inputs["input_ids"].shape[-1]  # type: ignore
    if use_adapter:
        generation_context = nullcontext()
    else:
        generation_context = model.disable_adapter()

    do_sample = DO_SAMPLE if not deterministic else False
    temperature = TEMPERATURE if not deterministic else 0.0
    top_p = TOP_P if not deterministic else 1.0

    model.eval()
    stopping_criteria = _build_stopping_criteria(cancel_event)
    with torch.inference_mode(), generation_context:
        output_ids = model.generate(
            **generation_inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=PAD_TOKEN_ID,
            stopping_criteria=stopping_criteria,
        )
    model.train()

    # Decode only the generated continuation
    generated = output_ids[0][input_len:]
    output_token_count = int(generated.shape[-1])
    return tokenizer.decode(generated, skip_special_tokens=True), output_token_count


def _input_token_counts(generation_inputs: BatchEncoding) -> list[int]:
    attention_mask = generation_inputs.get("attention_mask")
    if isinstance(attention_mask, torch.Tensor):
        return [int(value) for value in attention_mask.sum(dim=1).tolist()]
    input_ids = cast(torch.Tensor, generation_inputs["input_ids"])
    return [int(row.shape[-1]) for row in input_ids]


def _generate_texts_with_inputs(
    generation_inputs: BatchEncoding,
    use_adapter: bool = True,
    *,
    deterministic: bool = False,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[list[str], list[int], list[int]]:
    if use_adapter:
        generation_context = nullcontext()
    else:
        generation_context = model.disable_adapter()

    do_sample = DO_SAMPLE if not deterministic else False
    temperature = TEMPERATURE if not deterministic else 0.0
    top_p = TOP_P if not deterministic else 1.0

    model.eval()
    stopping_criteria = _build_stopping_criteria(cancel_event)
    with torch.inference_mode(), generation_context:
        output_ids = model.generate(
            **generation_inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=PAD_TOKEN_ID,
            stopping_criteria=stopping_criteria,
        )
    model.train()

    input_width = int(cast(torch.Tensor, generation_inputs["input_ids"]).shape[-1])
    decoded_outputs: list[str] = []
    output_token_counts: list[int] = []
    for row_idx in range(output_ids.shape[0]):
        generated = output_ids[row_idx][input_width:]
        output_token_counts.append(int(generated.shape[-1]))
        decoded_outputs.append(tokenizer.decode(generated, skip_special_tokens=True))

    return decoded_outputs, output_token_counts, _input_token_counts(generation_inputs)


def _generate_texts_with_split_on_oom(
    prompts: Sequence[str],
    *,
    use_adapter: bool = True,
    deterministic: bool = False,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[list[Optional[str]], list[int], list[int], list[bool]]:
    if not prompts:
        return [], [], [], []

    raw_answers: list[Optional[str]] = [None] * len(prompts)
    output_token_counts: list[int] = [0] * len(prompts)
    input_token_counts: list[int] = [0] * len(prompts)
    oom_failures: list[bool] = [False] * len(prompts)

    pending_chunks: list[tuple[list[int], list[str]]] = [
        (list(range(len(prompts))), list(prompts))
    ]

    while pending_chunks:
        chunk_indices, chunk_prompts = pending_chunks.pop()
        generation_inputs: Optional[BatchEncoding] = None
        try:
            generation_inputs = _prepare_generation_batch_inputs(chunk_prompts)
            chunk_answers, chunk_output_counts, chunk_input_counts = _generate_texts_with_inputs(
                generation_inputs,
                use_adapter=use_adapter,
                deterministic=deterministic,
                cancel_event=cancel_event,
            )
        except torch.cuda.OutOfMemoryError:
            chunk_input_counts = (
                _input_token_counts(generation_inputs)
                if generation_inputs is not None
                else [0] * len(chunk_prompts)
            )
            _clear_cuda_cache_if_needed(force=True)
            if len(chunk_prompts) <= 1:
                target_idx = chunk_indices[0]
                oom_failures[target_idx] = True
                input_token_counts[target_idx] += int(chunk_input_counts[0])
                continue

            midpoint = len(chunk_prompts) // 2
            pending_chunks.append((chunk_indices[midpoint:], chunk_prompts[midpoint:]))
            pending_chunks.append((chunk_indices[:midpoint], chunk_prompts[:midpoint]))
            continue
        finally:
            if generation_inputs is not None:
                try:
                    del generation_inputs
                except Exception:
                    pass

        if len(chunk_answers) != len(chunk_indices):
            raise RuntimeError("Batch generation invariant violated: answer count mismatch.")

        for local_idx, global_idx in enumerate(chunk_indices):
            raw_answers[global_idx] = chunk_answers[local_idx]
            output_token_counts[global_idx] += int(chunk_output_counts[local_idx])
            input_token_counts[global_idx] += int(chunk_input_counts[local_idx])

    return raw_answers, output_token_counts, input_token_counts, oom_failures


def _build_training_batch(prompt: str, ground_truth: str) -> tuple[BatchEncoding, int, int]:
    supervised_text = prompt + ground_truth
    batch = cast(BatchEncoding, tokenizer(supervised_text, return_tensors="pt"))
    
    input_ids = cast(torch.Tensor, batch["input_ids"])
    labels = input_ids.clone()

    # Measure prompt length from the same tokenization context
    prompt_only = cast(BatchEncoding, tokenizer(prompt, return_tensors="pt"))
    prompt_len = int(cast(torch.Tensor, prompt_only["input_ids"]).shape[-1])

    # Strip BOS token offset if tokenizer adds one to both
    if tokenizer.bos_token_id is not None:
        prompt_len -= 1

    prompt_tokens = int(min(prompt_len, int(labels.shape[-1])))
    labels[:, :prompt_tokens] = -100

    total_tokens = int(input_ids.shape[-1])
    target_tokens = max(0, total_tokens - prompt_tokens)
    if target_tokens <= 0:
        raise RuntimeError("Training batch has no target tokens after prompt masking.")
    batch["labels"] = labels
    return batch, prompt_tokens, target_tokens


def _train_once(
    optimizer: torch.optim.Optimizer,
    *,
    batch: BatchEncoding,
) -> None:
    if hasattr(model, "config") and getattr(model.config, "use_cache", None):
        model.config.use_cache = False
    optimizer.zero_grad(set_to_none=True)
    train_batch = None
    outputs = None
    loss = None
    try:
        train_batch = cast(BatchEncoding, batch.to(MODEL_DEVICE))
        outputs = model(**train_batch)
        loss = outputs.loss
        if loss is None:
            raise RuntimeError(
                "Model forward pass returned no loss; expected labels in train batch."
            )
        loss.backward()
        optimizer.step()
    finally:
        try:
            del loss, outputs, train_batch
        except Exception:
            pass


def _release_optimizer() -> None:
    global OPTIMIZER
    OPTIMIZER = None


def _clear_cuda_cache_if_needed(force: bool = False) -> None:
    if not torch.cuda.is_available():
        return
    reserved_gb = torch.cuda.memory_reserved() / 1e9
    if force or reserved_gb > MEMORY_THRESHOLD_GB:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _ensure_adapter_id(adapter_id: str) -> None:
    """Validate that the provided adapter_id matches the active worker adapter."""
    if not ACTIVE_ADAPTER_ID:
        raise HTTPException(
            status_code=400, detail="Adapter not initialized. Call /init_adapter first."
        )
    if adapter_id != ACTIVE_ADAPTER_ID:
        raise HTTPException(
            status_code=409,
            detail=f"Adapter ID mismatch for this worker (expected {ACTIVE_ADAPTER_ID}).",
        )


def _ensure_allowed_choices(raw_choices: Iterable[str]) -> set[str]:
    allowed: set[str] = set()
    for choice in raw_choices:
        cleaned = utils._clean_outcome(choice)
        if cleaned:
            allowed.add(cleaned)
    if not allowed:
        raise HTTPException(
            status_code=422, detail="answer_choices must contain at least one value."
        )
    return allowed


def _public_config() -> WorkerConfigResponse:
    config: Dict[str, str] = {}
    for key in EXPOSED_ENV_KEYS:
        value = os.getenv(key)
        if value is not None:
            config[key] = value
    return WorkerConfigResponse(config=config)


def _normalize_target_modules(raw_targets: Optional[object]) -> Sequence[str]:
    if raw_targets is None:
        return []
    if isinstance(raw_targets, str):
        return [item.strip() for item in raw_targets.split(",") if item.strip()]
    if isinstance(raw_targets, (list, tuple, set)):
        return [str(item).strip() for item in raw_targets if str(item).strip()]
    return [str(raw_targets).strip()] if str(raw_targets).strip() else []


def _active_peft_config():
    cfg = getattr(model, "peft_config", None)
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        active = getattr(model, "active_adapter", None)
        if isinstance(active, (list, tuple, set)):
            active = next(iter(active), None)
        if isinstance(active, str) and active in cfg:
            return cfg[active]
        return next(iter(cfg.values()), None)
    return cfg


def _count_lora_layers(target_modules: Sequence[str]) -> Tuple[int, Dict[str, int]]:
    counts = {name: 0 for name in target_modules}
    total = 0
    for module_name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            total += 1
            leaf_name = module_name.split(".")[-1]
            if leaf_name in counts:
                counts[leaf_name] += 1
    return total, counts


def _assert_adapter_applied(req: AdapterReloadRequest) -> None:
    cfg = _active_peft_config()
    if cfg is None:
        raise HTTPException(status_code=500, detail="PEFT config missing after reload.")

    if req.lora_r is not None and int(getattr(cfg, "r", -1)) != int(req.lora_r):
        raise HTTPException(
            status_code=500,
            detail=f"LoRA r mismatch after reload (expected {req.lora_r}, got {getattr(cfg, 'r', None)}).",
        )
    if req.lora_alpha is not None and int(getattr(cfg, "lora_alpha", -1)) != int(req.lora_alpha):
        raise HTTPException(
            status_code=500,
            detail=(
                "LoRA alpha mismatch after reload "
                f"(expected {req.lora_alpha}, got {getattr(cfg, 'lora_alpha', None)})."
            ),
        )
    if req.lora_dropout is not None:
        applied_dropout = float(getattr(cfg, "lora_dropout", -1.0))
        if abs(applied_dropout - float(req.lora_dropout)) > 1e-6:
            raise HTTPException(
                status_code=500,
                detail=(
                    "LoRA dropout mismatch after reload "
                    f"(expected {req.lora_dropout}, got {applied_dropout})."
                ),
            )

    requested_targets = _normalize_target_modules(req.lora_target_modules)
    applied_targets = _normalize_target_modules(getattr(cfg, "target_modules", None))
    if requested_targets and set(requested_targets) != set(applied_targets):
        raise HTTPException(
            status_code=500,
            detail=(
                "LoRA target_modules mismatch after reload "
                f"(expected {requested_targets}, got {applied_targets})."
            ),
        )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable_params <= 0:
        raise HTTPException(
            status_code=500,
            detail="No trainable LoRA parameters found after reload.",
        )

    lora_layer_count, per_target_counts = _count_lora_layers(requested_targets)
    if lora_layer_count <= 0:
        raise HTTPException(
            status_code=500,
            detail="No LoRA layers detected on the model after reload.",
        )
    missing_targets = [name for name, count in per_target_counts.items() if count == 0]
    if missing_targets:
        raise HTTPException(
            status_code=500,
            detail=(
                "No LoRA layers attached for target modules "
                f"{missing_targets}. Check LORA_TARGET_MODULES."
            ),
        )

    logging.info(
        "LoRA reload verified: r=%s alpha=%s dropout=%s targets=%s trainable_params=%s lora_layers=%s per_target=%s",
        getattr(cfg, "r", None),
        getattr(cfg, "lora_alpha", None),
        getattr(cfg, "lora_dropout", None),
        _normalize_target_modules(getattr(cfg, "target_modules", None)),
        trainable_params,
        lora_layer_count,
        per_target_counts,
    )


def _compute_base_adapter_state() -> dict:
    """
    Capture the model's initial LoRA adapter state.

    Important: LoRA A matrices are typically randomly initialized and B matrices start at zero.
    Resetting both A and B to zeros deadlocks learning (no gradient flow), so we must restore the
    original initialized adapter weights, not all-zeros tensors.
    """
    return extract_adapter_state(model)


def _base_adapter_state() -> dict:
    """
    Return a fresh copy of the precomputed base adapter state.

    Adapter structure is static after model load, so capture once at startup;
    return a clone to avoid accidental mutation by callers.
    """
    cloned: Dict[str, torch.Tensor] = {}
    for name, tensor in BASE_ADAPTER_STATE.items():
        cloned[name] = tensor.clone()
    return cloned


def _sanitize_component(value: str, *, label: str) -> str:
    trimmed = value.strip()
    if not trimmed:
        raise HTTPException(status_code=422, detail=f"{label} must be non-empty.")
    return _SAFE_COMPONENT.sub("_", trimmed)


def _checkpoint_root() -> Path:
    root = CHECKPOINT_ROOT_DIR.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if str(root).startswith("/tmp/") or str(root) == "/tmp":
        logging.warning(
            "LORA_CHECKPOINT_DIR=%s is on /tmp and is not durable across VM loss/reimage. "
            "Set LORA_CHECKPOINT_DIR to a persistent disk mount for durability.",
            root,
        )
    return root


def _checkpoint_path(*, adapter_id: str, tag: str) -> Path:
    safe_adapter_id = _sanitize_component(adapter_id, label="adapter_id")
    safe_tag = _sanitize_component(tag, label="tag")
    adapter_dir = _checkpoint_root() / safe_adapter_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    return adapter_dir / f"{safe_tag}.pt"


def _prune_old_best_checkpoints(*, adapter_id: str, keep_path: Path) -> None:
    safe_adapter_id = _sanitize_component(adapter_id, label="adapter_id")
    adapter_dir = _checkpoint_root() / safe_adapter_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    for path in adapter_dir.glob("best_epoch_*.pt"):
        if path == keep_path:
            continue
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed pruning older best checkpoints for adapter '{adapter_id}': {exc}",
            ) from exc


def _active_adapter_name() -> str:
    active_adapter = getattr(model, "active_adapter", None)
    if isinstance(active_adapter, (list, tuple, set)):
        active_adapter = next(iter(active_adapter), None)
    if not isinstance(active_adapter, str) or not active_adapter:
        raise HTTPException(
            status_code=500,
            detail="Model active_adapter is unavailable; cannot apply LoRA scale.",
        )
    return active_adapter


def _capture_lora_base_scaling() -> Dict[int, float]:
    active_adapter = _active_adapter_name()
    base_scaling: Dict[int, float] = {}
    for module in model.modules():
        scaling = getattr(module, "scaling", None)
        if isinstance(scaling, dict) and active_adapter in scaling:
            try:
                base_scaling[id(module)] = float(scaling[active_adapter])
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=500,
                    detail="Encountered non-numeric LoRA scaling value on model.",
                ) from exc
    if not base_scaling:
        raise HTTPException(status_code=500, detail="No LoRA layers found for active adapter.")
    return base_scaling


def _set_runtime_lora_scale(lambda_value: float) -> int:
    global CURRENT_LORA_SCALE, _LORA_BASE_SCALING

    if not math.isfinite(lambda_value):
        raise HTTPException(status_code=422, detail="lambda_value must be finite.")
    if lambda_value < 0.0:
        raise HTTPException(status_code=422, detail="lambda_value must be >= 0.")

    active_adapter = _active_adapter_name()
    if not _LORA_BASE_SCALING:
        _LORA_BASE_SCALING = _capture_lora_base_scaling()

    updated_layers = 0
    for module in model.modules():
        scaling = getattr(module, "scaling", None)
        if not isinstance(scaling, dict) or active_adapter not in scaling:
            continue

        base_scale = _LORA_BASE_SCALING.get(id(module))
        if base_scale is None:
            try:
                base_scale = float(scaling[active_adapter])
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=500,
                    detail="Encountered non-numeric LoRA scaling value on model.",
                ) from exc
            _LORA_BASE_SCALING[id(module)] = base_scale

        scaling[active_adapter] = float(base_scale * float(lambda_value))
        updated_layers += 1

    if updated_layers <= 0:
        raise HTTPException(status_code=500, detail="No LoRA layers were updated.")

    CURRENT_LORA_SCALE = float(lambda_value)
    return updated_layers


def generate(
    req: GenerateRequest,
    *,
    cancel_event: Optional[threading.Event] = None,
) -> GenerateResponse:
    _ensure_adapter_id(req.adapter_id)
    _clear_cuda_cache_if_needed()
    use_adapter = bool(req.use_adapter)
    deterministic = bool(req.deterministic)
    if ACTIVE_ADAPTER_ID is None:
        raise HTTPException(status_code=500, detail="Adapter state not initialized.")
    allowed_choices = _ensure_allowed_choices(req.answer_choices)
    perf_state = _apply_generate_performance_settings()
    try:
        logging.info(
            "generate: start adapter_id=%s use_adapter=%s deterministic=%s prompt_chars=%s choices=%s",
            req.adapter_id,
            use_adapter,
            bool(req.deterministic),
            len(req.prompt),
            len(req.answer_choices),
        )
        generation_inputs = _prepare_generation_inputs(req.prompt)
        input_tokens = int(generation_inputs["input_ids"].shape[-1])  # type: ignore[index]
        logging.info(
            "generate: tokenized adapter_id=%s input_tokens=%s",
            req.adapter_id,
            input_tokens,
        )
        attempted_answers: list[Optional[str]] = []
        answer = ""
        success = False
        output_tokens_total = 0

        for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
            try:
                raw_answer, output_tokens = _generate_text_with_inputs(
                    generation_inputs,
                    use_adapter=use_adapter,
                    deterministic=req.deterministic,
                    cancel_event=cancel_event,
                )
            except torch.cuda.OutOfMemoryError:
                attempted_answers.append("OOM ERROR")
                _clear_cuda_cache_if_needed(force=True)
                continue
            output_tokens_total += int(output_tokens)

            logging.info(
                "generate: attempt adapter_id=%s attempt=%s output_chars=%s",
                req.adapter_id,
                attempt,
                len(raw_answer),
            )
            normalized = utils._verify_response_text(raw_answer, allowed_choices)
            attempted_answers.append(raw_answer)
            logging.info(
                "generate: verify adapter_id=%s attempt=%s normalized=%s",
                req.adapter_id,
                attempt,
                bool(normalized),
            )
            if normalized:
                answer = normalized
                success = True
                break

        if not success:
            utils._log_generate_failure(
                prompt=req.prompt,
                answer_choices=list(req.answer_choices),
                attempted_answers=attempted_answers,
                adapter_id=req.adapter_id,
                use_adapter=use_adapter,
                log_path=GENERATE_FAIL_LOG_PATH,
            )

        logging.info(
            "generate: end adapter_id=%s success=%s attempts=%s",
            req.adapter_id,
            success,
            len(attempted_answers),
        )
        calls = len(attempted_answers)
        input_tokens_per_call = int(input_tokens)
        input_tokens_total = input_tokens_per_call * calls
        return GenerateResponse(
            answer=answer,
            success=success,
            attempts=calls,
            attempted_answers=attempted_answers,
            token_usage=TokenUsage(
                input_tokens=input_tokens_total,
                output_tokens=int(output_tokens_total),
                total_tokens=int(input_tokens_total + output_tokens_total),
                calls=calls,
                estimated_calls=0,
                source="exact",
            ),
        )
    finally:
        _restore_generate_performance_settings(perf_state)


def generate_batch(
    req: GenerateBatchRequest,
    *,
    cancel_event: Optional[threading.Event] = None,
) -> GenerateBatchResponse:
    _ensure_adapter_id(req.adapter_id)
    _clear_cuda_cache_if_needed()
    use_adapter = bool(req.use_adapter)
    deterministic = bool(req.deterministic)
    if ACTIVE_ADAPTER_ID is None:
        raise HTTPException(status_code=500, detail="Adapter state not initialized.")

    item_ids: list[str] = []
    prompts: list[str] = []
    allowed_choices_by_item: list[set[str]] = []
    for item in req.items:
        item_ids.append(str(item.item_id))
        prompts.append(item.prompt)
        allowed_choices_by_item.append(_ensure_allowed_choices(item.answer_choices))

    attempted_answers: list[list[Optional[str]]] = [[] for _ in req.items]
    final_answers: list[str] = ["" for _ in req.items]
    success_flags: list[bool] = [False for _ in req.items]
    input_tokens_total: list[int] = [0 for _ in req.items]
    output_tokens_total: list[int] = [0 for _ in req.items]

    perf_state = _apply_generate_performance_settings()
    try:
        logging.info(
            "generate_batch: start adapter_id=%s use_adapter=%s deterministic=%s items=%s",
            req.adapter_id,
            use_adapter,
            deterministic,
            len(req.items),
        )

        pending_indices = list(range(len(req.items)))
        for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
            if not pending_indices:
                break

            pending_prompts = [prompts[idx] for idx in pending_indices]
            (
                raw_outputs,
                output_token_counts,
                input_token_counts,
                oom_failures,
            ) = _generate_texts_with_split_on_oom(
                pending_prompts,
                use_adapter=use_adapter,
                deterministic=deterministic,
                cancel_event=cancel_event,
            )

            next_pending_indices: list[int] = []
            successes_this_attempt = 0
            for local_idx, item_idx in enumerate(pending_indices):
                input_tokens_total[item_idx] += int(input_token_counts[local_idx])
                if oom_failures[local_idx]:
                    attempted_answers[item_idx].append("OOM ERROR")
                    next_pending_indices.append(item_idx)
                    continue

                raw_answer = str(raw_outputs[local_idx] or "")
                output_tokens_total[item_idx] += int(output_token_counts[local_idx])
                attempted_answers[item_idx].append(raw_answer)
                normalized = utils._verify_response_text(
                    raw_answer,
                    allowed_choices_by_item[item_idx],
                )
                if normalized:
                    final_answers[item_idx] = normalized
                    success_flags[item_idx] = True
                    successes_this_attempt += 1
                else:
                    next_pending_indices.append(item_idx)

            logging.info(
                "generate_batch: attempt adapter_id=%s attempt=%s pending=%s successes=%s",
                req.adapter_id,
                attempt,
                len(next_pending_indices),
                successes_this_attempt,
            )
            pending_indices = next_pending_indices

        results: list[GenerateBatchResult] = []
        for item_idx, item in enumerate(req.items):
            if not success_flags[item_idx]:
                utils._log_generate_failure(
                    prompt=item.prompt,
                    answer_choices=list(item.answer_choices),
                    attempted_answers=attempted_answers[item_idx],
                    adapter_id=req.adapter_id,
                    use_adapter=use_adapter,
                    log_path=GENERATE_FAIL_LOG_PATH,
                )

            calls = len(attempted_answers[item_idx])
            token_usage = TokenUsage(
                input_tokens=int(input_tokens_total[item_idx]),
                output_tokens=int(output_tokens_total[item_idx]),
                total_tokens=int(input_tokens_total[item_idx] + output_tokens_total[item_idx]),
                calls=calls,
                estimated_calls=0,
                source="exact",
            )
            results.append(
                GenerateBatchResult(
                    item_id=item_ids[item_idx],
                    answer=final_answers[item_idx],
                    success=success_flags[item_idx],
                    attempts=calls,
                    attempted_answers=attempted_answers[item_idx],
                    token_usage=token_usage,
                )
            )

        logging.info(
            "generate_batch: end adapter_id=%s success_count=%s item_count=%s",
            req.adapter_id,
            sum(1 for succeeded in success_flags if succeeded),
            len(req.items),
        )
        return GenerateBatchResponse(results=results)
    finally:
        _restore_generate_performance_settings(perf_state)


def train_step(req: TrainStepRequest) -> TrainStepResponse:
    global OPTIMIZER
    _ensure_adapter_id(req.adapter_id)
    _clear_cuda_cache_if_needed()
    if OPTIMIZER is None:
        OPTIMIZER = _fresh_optimizer()
    train_input_tokens_total = 0
    train_output_tokens_total = 0
    train_calls = 0

    def _clear_failed_step_gradients() -> None:
        optimizer = OPTIMIZER
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

    def _raise_oom() -> None:
        _clear_failed_step_gradients()
        _clear_cuda_cache_if_needed(force=True)
        raise HTTPException(
            status_code=503,
            detail={
                "error_type": "cuda_oom",
                "message": "CUDA out of memory during train_step.",
                "retryable": True,
            },
        )

    def _raise_unexpected(exc: Exception) -> None:
        _clear_cuda_cache_if_needed(force=True)
        _release_optimizer()
        logging.error("train_step: %s", type(exc).__name__, exc_info=False)
        raise HTTPException(
            status_code=500,
            detail={
                "error_type": type(exc).__name__,
                "message": str(exc),
                "retryable": False,
            },
        )

    def _run_train_attempt(prompt: str) -> None:
        nonlocal train_input_tokens_total, train_output_tokens_total, train_calls
        batch: Optional[BatchEncoding] = None
        try:
            batch, input_tokens, output_tokens = _build_training_batch(prompt, req.ground_truth)
            train_input_tokens_total += int(input_tokens)
            train_output_tokens_total += int(output_tokens)
            train_calls += 1
            _train_once(
                cast(torch.optim.Optimizer, OPTIMIZER),
                batch=batch,
            )
        finally:
            try:
                del batch
            except Exception:
                pass

    try:
        _run_train_attempt(req.prompt)
    except torch.cuda.OutOfMemoryError:
        if not req.fallback_prompt:
            _raise_oom()
        _clear_failed_step_gradients()
        _clear_cuda_cache_if_needed(force=True)
        fallback_prompt = cast(str, req.fallback_prompt)
        try:
            _run_train_attempt(fallback_prompt)
        except torch.cuda.OutOfMemoryError:
            _raise_oom()
        except Exception as exc:
            _raise_unexpected(exc)
    except Exception as exc:
        _raise_unexpected(exc)

    return TrainStepResponse(
        adapter_id=req.adapter_id,
        token_usage=TokenUsage(
            input_tokens=int(train_input_tokens_total),
            output_tokens=int(train_output_tokens_total),
            total_tokens=int(train_input_tokens_total + train_output_tokens_total),
            calls=int(train_calls),
            estimated_calls=0,
            source="exact",
        ),
    )


def init_adapter(req: AdapterInitRequest) -> AdapterInitResponse:
    global ACTIVE_ADAPTER_ID, OPTIMIZER
    _release_optimizer()
    load_adapter_state(model, _base_adapter_state())
    ACTIVE_ADAPTER_ID = req.adapter_id
    OPTIMIZER = _fresh_optimizer()
    _clear_cuda_cache_if_needed(force=True)
    return AdapterInitResponse(adapter_id=req.adapter_id)


def clear_adapter(req: AdapterClearRequest) -> AdapterClearResponse:
    global ACTIVE_ADAPTER_ID
    _ensure_adapter_id(req.adapter_id)
    load_adapter_state(model, _base_adapter_state())
    _release_optimizer()
    _clear_cuda_cache_if_needed(force=True)
    ACTIVE_ADAPTER_ID = None
    return AdapterClearResponse(adapter_id=req.adapter_id)


def save_adapter_checkpoint(req: AdapterCheckpointRequest) -> AdapterCheckpointResponse:
    _ensure_adapter_id(req.adapter_id)
    checkpoint_path = _checkpoint_path(adapter_id=req.adapter_id, tag=req.tag)
    tmp_path = checkpoint_path.with_name(
        f"{checkpoint_path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    )

    adapter_state = {
        name: tensor.detach().clone().cpu()
        for name, tensor in extract_adapter_state(model).items()
    }
    if not adapter_state:
        raise HTTPException(status_code=500, detail="No adapter weights found to persist.")

    try:
        torch.save(adapter_state, tmp_path)
        os.replace(tmp_path, checkpoint_path)
        if req.tag.startswith("best_epoch_"):
            _prune_old_best_checkpoints(adapter_id=req.adapter_id, keep_path=checkpoint_path)
    except Exception as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save adapter checkpoint '{req.tag}': {exc}",
        ) from exc

    checkpoint_bytes = checkpoint_path.stat().st_size
    logging.info(
        "save_adapter_checkpoint: adapter_id=%s tag=%s bytes=%s path=%s",
        req.adapter_id,
        req.tag,
        checkpoint_bytes,
        checkpoint_path,
    )
    return AdapterCheckpointResponse(
        adapter_id=req.adapter_id,
        tag=req.tag,
        checkpoint_path=str(checkpoint_path),
        checkpoint_bytes=int(checkpoint_bytes),
    )


def load_adapter_checkpoint(req: AdapterCheckpointRequest) -> AdapterCheckpointResponse:
    global OPTIMIZER

    _ensure_adapter_id(req.adapter_id)
    checkpoint_path = _checkpoint_path(adapter_id=req.adapter_id, tag=req.tag)
    if not checkpoint_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Checkpoint not found for adapter '{req.adapter_id}' and tag '{req.tag}'.",
        )

    try:
        checkpoint_data = torch.load(checkpoint_path, map_location="cpu")
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load checkpoint '{req.tag}': {exc}",
        ) from exc
    if not isinstance(checkpoint_data, dict) or not checkpoint_data:
        raise HTTPException(
            status_code=500,
            detail=f"Checkpoint '{req.tag}' is empty or malformed.",
        )

    _release_optimizer()
    load_adapter_state(model, checkpoint_data)
    OPTIMIZER = _fresh_optimizer()
    _set_runtime_lora_scale(CURRENT_LORA_SCALE)
    _clear_cuda_cache_if_needed(force=True)

    checkpoint_bytes = checkpoint_path.stat().st_size
    logging.info(
        "load_adapter_checkpoint: adapter_id=%s tag=%s bytes=%s path=%s lambda=%s",
        req.adapter_id,
        req.tag,
        checkpoint_bytes,
        checkpoint_path,
        CURRENT_LORA_SCALE,
    )
    return AdapterCheckpointResponse(
        adapter_id=req.adapter_id,
        tag=req.tag,
        checkpoint_path=str(checkpoint_path),
        checkpoint_bytes=int(checkpoint_bytes),
    )


def set_lora_scale(req: SetLoraScaleRequest) -> SetLoraScaleResponse:
    _ensure_adapter_id(req.adapter_id)
    updated_layers = _set_runtime_lora_scale(float(req.lambda_value))
    logging.info(
        "set_lora_scale: adapter_id=%s lambda=%s updated_layers=%s",
        req.adapter_id,
        req.lambda_value,
        updated_layers,
    )
    return SetLoraScaleResponse(
        adapter_id=req.adapter_id,
        lambda_value=float(req.lambda_value),
        updated_layers=updated_layers,
    )


def bake_lora_scale(req: BakeLoraScaleRequest) -> BakeLoraScaleResponse:
    global OPTIMIZER
    _ensure_adapter_id(req.adapter_id)

    scale = float(req.scale)
    if not math.isfinite(scale):
        raise HTTPException(status_code=422, detail="scale must be finite.")
    if scale < 0.0:
        raise HTTPException(status_code=422, detail="scale must be >= 0.")

    bake_factor = math.sqrt(scale)
    adapter_state = extract_adapter_state(model)
    if not adapter_state:
        raise HTTPException(status_code=500, detail="No adapter weights available to bake.")

    updated_tensors = 0
    baked_state: Dict[str, torch.Tensor] = {}
    for name, tensor in adapter_state.items():
        if not isinstance(tensor, torch.Tensor):
            raise HTTPException(
                status_code=500,
                detail=f"Adapter state tensor '{name}' is not a torch.Tensor.",
            )
        if "lora_A" in name or "lora_B" in name:
            baked_state[name] = tensor * bake_factor
            updated_tensors += 1
        else:
            baked_state[name] = tensor

    if updated_tensors <= 0:
        raise HTTPException(
            status_code=500,
            detail="No LoRA A/B tensors were found for bake scaling.",
        )

    _release_optimizer()
    load_adapter_state(model, baked_state)
    OPTIMIZER = _fresh_optimizer()
    _set_runtime_lora_scale(1.0)
    _clear_cuda_cache_if_needed(force=True)

    logging.info(
        "bake_lora_scale: adapter_id=%s scale=%s bake_factor=%s updated_tensors=%s",
        req.adapter_id,
        scale,
        bake_factor,
        updated_tensors,
    )
    return BakeLoraScaleResponse(
        adapter_id=req.adapter_id,
        scale=scale,
        bake_factor=bake_factor,
        updated_tensors=updated_tensors,
    )


def read_config() -> WorkerConfigResponse:
    return _public_config()


def reload_adapter(req: AdapterReloadRequest) -> AdapterReloadResponse:
    global ACTIVE_ADAPTER_ID, OPTIMIZER, BASE_ADAPTER_STATE, MODEL_DEVICE, PAD_TOKEN_ID, model, tokenizer
    global _LORA_BASE_SCALING

    updates: Dict[str, str] = {}
    if req.lora_r is not None:
        updates["LORA_R"] = str(req.lora_r)
    if req.lora_alpha is not None:
        updates["LORA_ALPHA"] = str(req.lora_alpha)
    if req.lora_dropout is not None:
        updates["LORA_DROPOUT"] = str(req.lora_dropout)
    if req.lora_target_modules is not None:
        updates["LORA_TARGET_MODULES"] = req.lora_target_modules
    if req.lora_dtype is not None:
        updates["LORA_DTYPE"] = req.lora_dtype
    if req.lora_model_name is not None:
        updates["LORA_MODEL_NAME"] = req.lora_model_name

    for key, value in updates.items():
        os.environ[key] = value

    _release_optimizer()
    ACTIVE_ADAPTER_ID = None

    try:
        del model
        del tokenizer
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tokenizer, model = load_model()
    if tokenizer.pad_token_id is None:
        raise RuntimeError("tokenizer.pad_token_id is not set.")
    PAD_TOKEN_ID = cast(int, tokenizer.pad_token_id)
    MODEL_DEVICE = next(model.parameters()).device
    BASE_ADAPTER_STATE = _compute_base_adapter_state()
    _LORA_BASE_SCALING = _capture_lora_base_scaling()
    _set_runtime_lora_scale(CURRENT_LORA_SCALE)
    OPTIMIZER = None

    _assert_adapter_applied(req)

    config = _public_config().config
    return AdapterReloadResponse(ok=True, config=config)


def get_adapter_buffer() -> io.BytesIO:
    if ACTIVE_ADAPTER_ID is None:
        raise HTTPException(status_code=400, detail="Adapter not initialized.")

    buffer = io.BytesIO()
    adapter_state: Dict[str, torch.Tensor] = {}
    for name, tensor in extract_adapter_state(model).items():
        adapter_state[name] = tensor.detach().clone().cpu()
    torch.save(adapter_state, buffer)
    buffer.seek(0)
    return buffer


# Capture the initial adapter once at startup to avoid recomputing on every request.
BASE_ADAPTER_STATE = _compute_base_adapter_state()
_checkpoint_root()
_LORA_BASE_SCALING = _capture_lora_base_scaling()
_set_runtime_lora_scale(1.0)
OPTIMIZER = None
