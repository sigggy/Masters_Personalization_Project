from __future__ import annotations

import asyncio
import os
import time
from ipaddress import ip_address
from typing import Any, Callable, List

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from .config import AgentApiConfig
from .db import Database, apply_statement_timeout
from .limiter import OverloadedError, RequestLimiter
from .schemas import (
    GetUserBetStatsRequest,
    ListUserBetsRecentRequest,
    SearchContractCommentEmbeddingsRequest,
    SearchUserBetEmbeddingsRequest,
    ToolErrorResponse,
    ToolResponse,
    ErrorCode,
)
from .service import (
    Embedder,
    get_user_bet_stats,
    list_user_bets_recent,
    search_contract_comment_embeddings,
    search_user_bet_embeddings,
)


class ToolAPIError(RuntimeError):
    def __init__(self, *, code: ErrorCode, message: str, retryable: bool = False, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.status = status


app = FastAPI(title="Agent Tool API", version="0.1.0")

_config = AgentApiConfig()
_db = Database.from_config(_config)
_limiter = RequestLimiter(_config.max_concurrent_requests)
_embedder = Embedder(_config)


@app.exception_handler(ToolAPIError)
async def _tool_api_error_handler(_: Request, exc: ToolAPIError):
    payload = ToolResponse(
        ok=False,
        error=ToolErrorResponse(code=exc.code, message=exc.message, retryable=exc.retryable),
    )
    return JSONResponse(status_code=exc.status, content=payload.model_dump())


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(_: Request, exc: RequestValidationError):
    payload = ToolResponse(
        ok=False,
        error=ToolErrorResponse(
            code=ErrorCode.INVALID_REQUEST,
            message=str(exc),
            retryable=False,
        ),
    )
    return JSONResponse(status_code=400, content=payload.model_dump())


@app.get("/health", summary="Health check")
async def health() -> dict[str, Any]:
    return {"status": "ok"}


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
    provided_key = request.headers.get(_config.api_key_header)
    return bool(provided_key and provided_key in _config.api_keys)


@app.middleware("http")
async def _require_private_or_authenticated_access(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)

    if _request_is_private_client(request) or _request_has_valid_api_key(request):
        return await call_next(request)

    if _config.api_keys:
        payload = ToolResponse(
            ok=False,
            error=ToolErrorResponse(
                code=ErrorCode.UNAUTHORIZED,
                message="Invalid or missing API key.",
                retryable=False,
            ),
        )
        return JSONResponse(status_code=401, content=payload.model_dump())

    payload = ToolResponse(
        ok=False,
        error=ToolErrorResponse(
            code=ErrorCode.UNAUTHORIZED,
            message=(
                "This service only accepts private-network or loopback clients by default. "
                "Set AGENT_TOOL_API_KEYS to allow authenticated non-private callers."
            ),
            retryable=False,
        ),
    )
    return JSONResponse(status_code=403, content=payload.model_dump())


def _run_with_session(handler: Callable[..., Any], *args: Any, warnings: List[str]) -> Any:
    session = _db.session()
    try:
        with session.begin():
            apply_statement_timeout(session, timeout_ms=_config.statement_timeout_ms)
            return handler(session, _config, *args, warnings=warnings)
    finally:
        session.close()


async def _execute(
    handler: Callable[..., Any],
    *args: Any,
) -> ToolResponse:
    start = time.perf_counter()
    warnings: List[str] = []
    try:
        async with _limiter.slot(timeout_s=_config.queue_timeout_s):
            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        _run_with_session, handler, *args, warnings=warnings
                    ),
                    timeout=_config.query_timeout_s,
                )
            except asyncio.TimeoutError as exc:
                raise ToolAPIError(
                    code=ErrorCode.TIMEOUT,
                    message="Query timed out.",
                    retryable=True,
                    status=504,
                ) from exc
    except OverloadedError as exc:
        raise ToolAPIError(
            code=ErrorCode.OVERLOADED,
            message="Request queue timeout.",
            retryable=True,
            status=429,
        ) from exc
    except ValueError as exc:
        raise ToolAPIError(
            code=ErrorCode.INVALID_REQUEST,
            message=str(exc),
            retryable=False,
            status=400,
        ) from exc
    except RuntimeError as exc:
        raise ToolAPIError(
            code=ErrorCode.INTERNAL_ERROR,
            message=str(exc),
            retryable=False,
            status=500,
        ) from exc

    elapsed_ms = int((time.perf_counter() - start) * 1000)
    return ToolResponse(
        ok=True,
        data=result.model_dump(),
        warnings=warnings,
        elapsed_ms=elapsed_ms,
    )


@app.post("/list_user_bets_recent", response_model=ToolResponse)
async def list_user_bets_recent_endpoint(request: ListUserBetsRecentRequest) -> ToolResponse:
    return await _execute(list_user_bets_recent, request)


@app.post("/get_user_bet_stats", response_model=ToolResponse)
async def get_user_bet_stats_endpoint(request: GetUserBetStatsRequest) -> ToolResponse:
    return await _execute(get_user_bet_stats, request)


@app.post("/search_user_bet_embeddings", response_model=ToolResponse)
async def search_user_bet_embeddings_endpoint(
    request: SearchUserBetEmbeddingsRequest,
) -> ToolResponse:
    return await _execute(search_user_bet_embeddings, _embedder, request)


@app.post("/search_contract_comment_embeddings", response_model=ToolResponse)
async def search_contract_comment_embeddings_endpoint(
    request: SearchContractCommentEmbeddingsRequest,
) -> ToolResponse:
    return await _execute(search_contract_comment_embeddings, _embedder, request)


def main() -> None:
    import uvicorn

    uvicorn.run(
        "manifold_experiments.agent_api.main:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8090")),
    )


if __name__ == "__main__":
    main()
