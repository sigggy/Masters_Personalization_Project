from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    calls: int = Field(default=0, ge=0)
    estimated_calls: int = Field(default=0, ge=0)
    source: str = Field(default="exact")


class GenerateRequest(BaseModel):
    adapter_id: str = Field(..., description="Identifier for the active adapter managed by the worker.")
    prompt: str = Field(..., description="User prompt to feed into the base model.")
    answer_choices: List[str] = Field(
        ...,
        description="List of permissible answer choices (should be uppercase).",
        min_length=1,
    )
    use_adapter: bool = Field(
        default=True,
        description="If true, generate using the stored adapter; set to false to run against the base model only.",
    )
    deterministic: bool = Field(
        default=False,
        description="If true, force deterministic generation (disable sampling).",
    )


class GenerateResponse(BaseModel):
    answer: str
    success: bool
    attempts: int
    attempted_answers: List[Optional[str]]
    token_usage: Optional[TokenUsage] = None


class GenerateBatchItem(BaseModel):
    item_id: str = Field(..., description="Stable identifier for this generation item.")
    prompt: str = Field(..., description="Prompt to feed into the model for this item.")
    answer_choices: List[str] = Field(
        ...,
        description="Permissible answer choices for this specific item.",
        min_length=1,
    )


class GenerateBatchRequest(BaseModel):
    adapter_id: str = Field(..., description="Identifier for the active adapter managed by the worker.")
    items: List[GenerateBatchItem] = Field(
        ...,
        description="Generation items to evaluate in one request.",
        min_length=1,
    )
    use_adapter: bool = Field(
        default=True,
        description="If true, generate using the stored adapter; set to false to run against the base model only.",
    )
    deterministic: bool = Field(
        default=False,
        description="If true, force deterministic generation (disable sampling).",
    )


class GenerateBatchResult(BaseModel):
    item_id: str
    answer: str
    success: bool
    attempts: int
    attempted_answers: List[Optional[str]]
    token_usage: Optional[TokenUsage] = None


class GenerateBatchResponse(BaseModel):
    results: List[GenerateBatchResult]


class TrainStepRequest(BaseModel):
    adapter_id: str = Field(..., description="Identifier for the active adapter managed by the worker.")
    prompt: str
    fallback_prompt: Optional[str] = Field(
        default=None,
        description="Optional fallback prompt for retrying after OOM.",
    )
    ground_truth: str


class TrainStepResponse(BaseModel):
    adapter_id: str
    answer: Optional[str] = None
    token_usage: Optional[TokenUsage] = None


class WorkerConfigResponse(BaseModel):
    config: Dict[str, str]


class AdapterInitRequest(BaseModel):
    adapter_id: str = Field(..., description="Identifier for the adapter this worker should manage.")


class AdapterInitResponse(BaseModel):
    adapter_id: str


class AdapterClearRequest(BaseModel):
    adapter_id: str = Field(..., description="Identifier for the adapter to clear from this worker.")


class AdapterClearResponse(BaseModel):
    adapter_id: str


class AdapterCheckpointRequest(BaseModel):
    adapter_id: str = Field(..., description="Identifier for the active adapter managed by the worker.")
    tag: str = Field(
        ...,
        description="Checkpoint tag to save/load (for example: last, best).",
        min_length=1,
        max_length=128,
    )


class AdapterCheckpointResponse(BaseModel):
    adapter_id: str
    tag: str
    checkpoint_path: str
    checkpoint_bytes: int


class SetLoraScaleRequest(BaseModel):
    adapter_id: str = Field(..., description="Identifier for the active adapter managed by the worker.")
    lambda_value: float = Field(
        ...,
        description="LoRA mixing multiplier. 0.0 disables adapter effect; 1.0 applies full adapter effect.",
        ge=0.0,
    )


class SetLoraScaleResponse(BaseModel):
    adapter_id: str
    lambda_value: float
    updated_layers: int


class BakeLoraScaleRequest(BaseModel):
    adapter_id: str = Field(..., description="Identifier for the active adapter managed by the worker.")
    scale: float = Field(
        ...,
        description="LoRA magnitude multiplier to bake into adapter weights.",
        ge=0.0,
    )


class BakeLoraScaleResponse(BaseModel):
    adapter_id: str
    scale: float
    bake_factor: float
    updated_tensors: int


class AdapterReloadRequest(BaseModel):
    lora_r: Optional[int] = Field(default=None, description="Override LORA_R for the worker.")
    lora_alpha: Optional[int] = Field(default=None, description="Override LORA_ALPHA for the worker.")
    lora_dropout: Optional[float] = Field(default=None, description="Override LORA_DROPOUT for the worker.")
    lora_target_modules: Optional[str] = Field(
        default=None,
        description="Override LORA_TARGET_MODULES (comma-separated).",
    )
    lora_dtype: Optional[str] = Field(default=None, description="Override LORA_DTYPE for the worker.")
    lora_model_name: Optional[str] = Field(default=None, description="Override LORA_MODEL_NAME for the worker.")


class AdapterReloadResponse(BaseModel):
    ok: bool
    config: Dict[str, str]
