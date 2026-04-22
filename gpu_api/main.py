from __future__ import annotations

import logging
import os
import time
from ipaddress import ip_address
from threading import Event, Lock
from typing import Optional

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

import core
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
    GenerateRequest,
    GenerateResponse,
    SetLoraScaleRequest,
    SetLoraScaleResponse,
    TrainStepRequest,
    TrainStepResponse,
    WorkerConfigResponse,
)

app = FastAPI(title="LoRA Worker", version="0.1.0")
worker_lock = Lock()
_cancel_lock = Lock()
_active_cancel_event: Optional[Event] = None
_WORKER_API_KEYS = {
    value.strip() for value in os.getenv("GPU_API_KEYS", "").split(",") if value.strip()
}
_WORKER_API_KEY_HEADER = os.getenv("GPU_API_KEY_HEADER", "X-API-Key").strip() or "X-API-Key"


def _signal_cancel() -> None:
    global _active_cancel_event
    with _cancel_lock:
        if _active_cancel_event is not None:
            _active_cancel_event.set()


def _set_active_cancel_event(event: Event) -> None:
    global _active_cancel_event
    with _cancel_lock:
        _active_cancel_event = event


def _clear_active_cancel_event(event: Event) -> None:
    global _active_cancel_event
    with _cancel_lock:
        if _active_cancel_event is event:
            _active_cancel_event = None


def _request_is_private_client(request: Request) -> bool:
    if request.client is None or not request.client.host:
        return False
    host = request.client.host
    if host == "localhost":
        return True
    try:
        address = ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private


def _request_has_valid_api_key(request: Request) -> bool:
    if not _WORKER_API_KEYS:
        return False
    provided_key = request.headers.get(_WORKER_API_KEY_HEADER)
    return bool(provided_key and provided_key in _WORKER_API_KEYS)


@app.middleware("http")
async def _require_private_or_authenticated_access(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)

    if _request_is_private_client(request) or _request_has_valid_api_key(request):
        return await call_next(request)

    if _WORKER_API_KEYS:
        return JSONResponse(
            status_code=401,
            content={"detail": "Invalid or missing API key."},
        )

    return JSONResponse(
        status_code=403,
        content={
            "detail": (
                "This service only accepts private-network or loopback clients by default. "
                "Set GPU_API_KEYS to allow authenticated non-private callers."
            )
        },
    )


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    if worker_lock.locked():
        _signal_cancel()
    start_wait = time.perf_counter()
    worker_lock.acquire()
    wait_s = time.perf_counter() - start_wait
    if wait_s > 0.05:
        logging.info(
            "generate: waited_for_lock_s=%.3f adapter_id=%s",
            wait_s,
            req.adapter_id,
        )
    cancel_event = Event()
    _set_active_cancel_event(cancel_event)
    try:
        return core.generate(req, cancel_event=cancel_event)
    finally:
        _clear_active_cancel_event(cancel_event)
        worker_lock.release()


@app.post("/generate_batch", response_model=GenerateBatchResponse)
def generate_batch(req: GenerateBatchRequest) -> GenerateBatchResponse:
    if worker_lock.locked():
        _signal_cancel()
    start_wait = time.perf_counter()
    worker_lock.acquire()
    wait_s = time.perf_counter() - start_wait
    if wait_s > 0.05:
        logging.info(
            "generate_batch: waited_for_lock_s=%.3f adapter_id=%s",
            wait_s,
            req.adapter_id,
        )
    cancel_event = Event()
    _set_active_cancel_event(cancel_event)
    try:
        return core.generate_batch(req, cancel_event=cancel_event)
    finally:
        _clear_active_cancel_event(cancel_event)
        worker_lock.release()


@app.post("/train_step", response_model=TrainStepResponse)
def train_step(req: TrainStepRequest) -> TrainStepResponse:
    with worker_lock:
        return core.train_step(req)


@app.post("/init_adapter", response_model=AdapterInitResponse)
def init_adapter(req: AdapterInitRequest) -> AdapterInitResponse:
    with worker_lock:
        return core.init_adapter(req)


@app.post("/clear_adapter", response_model=AdapterClearResponse)
def clear_adapter(req: AdapterClearRequest) -> AdapterClearResponse:
    with worker_lock:
        return core.clear_adapter(req)


@app.post("/save_adapter_checkpoint", response_model=AdapterCheckpointResponse)
def save_adapter_checkpoint(req: AdapterCheckpointRequest) -> AdapterCheckpointResponse:
    with worker_lock:
        return core.save_adapter_checkpoint(req)


@app.post("/load_adapter_checkpoint", response_model=AdapterCheckpointResponse)
def load_adapter_checkpoint(req: AdapterCheckpointRequest) -> AdapterCheckpointResponse:
    with worker_lock:
        return core.load_adapter_checkpoint(req)


@app.post("/set_lora_scale", response_model=SetLoraScaleResponse)
def set_lora_scale(req: SetLoraScaleRequest) -> SetLoraScaleResponse:
    with worker_lock:
        return core.set_lora_scale(req)


@app.post("/adapter/bake_scale", response_model=BakeLoraScaleResponse)
def bake_lora_scale(req: BakeLoraScaleRequest) -> BakeLoraScaleResponse:
    with worker_lock:
        return core.bake_lora_scale(req)


@app.post("/reload_adapter", response_model=AdapterReloadResponse)
def reload_adapter(req: AdapterReloadRequest) -> AdapterReloadResponse:
    with worker_lock:
        return core.reload_adapter(req)


@app.get("/config", response_model=WorkerConfigResponse)
def read_config() -> WorkerConfigResponse:
    return core.read_config()


@app.get("/health")
def healthcheck():
    return {"status": "ok"}


@app.get("/get_adapter")
def get_adapter():
    buffer = core.get_adapter_buffer()
    return StreamingResponse(
        buffer,
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="adapter.pt"'},
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")
    uvicorn.run(app, host=host, port=port)
