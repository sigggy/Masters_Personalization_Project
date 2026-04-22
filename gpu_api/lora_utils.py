from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from torch import nn


def _model_device(model: nn.Module) -> torch.device:
    """Helper that returns the device where the PEFT adapter weights live."""
    return next(model.parameters()).device


def _model_dtype(model: nn.Module) -> torch.dtype:
    return next(model.parameters()).dtype


def load_adapter_state(model: nn.Module, adapter_state: Optional[Dict[str, Any]]) -> None:
    if not adapter_state:
        return

    device = _model_device(model)
    dtype = _model_dtype(model)
    state = {}

    for key, value in adapter_state.items():
        if isinstance(value, torch.Tensor):
            tensor = value.to(device=device, dtype=dtype)
        else:
            tensor = torch.tensor(value, dtype=dtype, device=device)
        state[key] = tensor

    set_peft_model_state_dict(model, state, adapter_name=model.active_adapter)


def extract_adapter_state(model: nn.Module) -> Dict[str, Any]:
    """
    Returns the current LoRA adapter weights as tensors (on the model device).
    """
    state = get_peft_model_state_dict(model, adapter_name=model.active_adapter)
    return {key: tensor.detach().clone() for key, tensor in state.items()}
