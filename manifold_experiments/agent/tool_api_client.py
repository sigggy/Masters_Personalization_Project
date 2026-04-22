from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

try:
    import requests
    from requests.exceptions import Timeout, RequestException
except ImportError:  # pragma: no cover - optional until HTTP providers used
    requests = None  # type: ignore[assignment]
    Timeout = RequestException = Exception  # type: ignore

from .models import ToolCall, ToolResult

_TOOL_ENDPOINTS: Dict[str, str] = {
    "list_user_bets_recent": "/list_user_bets_recent",
    "get_user_bet_stats": "/get_user_bet_stats",
    "search_user_bet_embeddings": "/search_user_bet_embeddings",
    "search_contract_comment_embeddings": "/search_contract_comment_embeddings",
}


class AgentToolClient:
    """HTTP client for the Agent Tool API with request logging."""

    _file_handler: logging.Handler | None = None
    _file_handler_path: str | None = None

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: int = 30,
        request_logging_enabled: bool = True,
    ) -> None:
        if requests is None:
            raise RuntimeError("requests is required for AgentToolClient.")
        if not base_url:
            raise ValueError("AgentToolClient requires a base_url.")

        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.logger = logging.getLogger(__name__)
        self._netloc = urlsplit(self.base_url).netloc or self.base_url
        self._timeout_s = timeout_s
        self._request_logging_enabled = request_logging_enabled
        self._log_truncate_chars = 200

    @classmethod
    def configure_file_logging(cls, log_path: str) -> None:
        path = Path(log_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        resolved = str(path.resolve())

        if cls._file_handler_path == resolved:
            return

        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)

        if cls._file_handler is not None:
            logger.removeHandler(cls._file_handler)
            try:
                cls._file_handler.close()
            except Exception:
                pass

        handler = logging.FileHandler(resolved, encoding="utf-8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
        logger.addHandler(handler)

        cls._file_handler = handler
        cls._file_handler_path = resolved

    def call(self, tool_call: ToolCall) -> ToolResult:
        path = _TOOL_ENDPOINTS.get(tool_call.name)
        if not path:
            error = f"Unknown tool: {tool_call.name}"
            return ToolResult(name=tool_call.name, ok=False, data={"error": error}, error=error)

        payload = dict(tool_call.arguments or {})
        start = self._log_request(method="POST", path=path, payload=payload, timeout=self._timeout_s)

        try:
            resp = self.session.post(
                f"{self.base_url}{path}",
                json=payload,
                timeout=self._timeout_s,
            )
            self._log_response(
                method="POST",
                path=path,
                status=resp.status_code,
                elapsed_s=time.perf_counter() - start,
            )
        except Timeout as exc:
            self._log_error(
                method="POST",
                path=path,
                elapsed_s=time.perf_counter() - start,
                err=exc,
            )
            message = f"Tool API {self.base_url} timed out calling {path} (timeout={self._timeout_s}s)."
            return ToolResult(name=tool_call.name, ok=False, data={"error": message}, error=message)
        except RequestException as exc:
            self._log_error(
                method="POST",
                path=path,
                elapsed_s=time.perf_counter() - start,
                err=exc,
            )
            message = f"Tool API {self.base_url} request failed: {exc}"
            return ToolResult(name=tool_call.name, ok=False, data={"error": message}, error=message)

        try:
            body = resp.json()
        except ValueError:
            message = "Tool API returned non-JSON response."
            return ToolResult(name=tool_call.name, ok=False, data={"error": message}, error=message)

        if isinstance(body, dict) and body.get("ok") is True:
            return ToolResult(name=tool_call.name, ok=True, data=body.get("data"))

        error_message, error_payload = self._extract_error(body)
        error_data: Dict[str, Any] = {"error": error_payload, "status": resp.status_code}
        if isinstance(body, dict) and body.get("warnings"):
            error_data["warnings"] = body.get("warnings")
        return ToolResult(
            name=tool_call.name,
            ok=False,
            data=error_data,
            error=error_message,
        )

    def _truncate_value(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        if len(value) <= self._log_truncate_chars:
            return value
        return f"{value[:self._log_truncate_chars]}...(+{len(value) - self._log_truncate_chars} chars)"

    def _truncate_payload(self, payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if payload is None:
            return None
        truncated: Dict[str, Any] = {}
        for key, value in payload.items():
            if isinstance(value, str):
                truncated[key] = self._truncate_value(value)
                if key in {"prompt", "ground_truth", "fallback_prompt", "query_text"}:
                    truncated[f"{key}_chars"] = len(value)
            elif isinstance(value, list):
                truncated[key] = [self._truncate_value(item) for item in value]
            elif isinstance(value, dict):
                truncated[key] = {k: self._truncate_value(v) for k, v in value.items()}
            else:
                truncated[key] = value
        return truncated

    def _log_request(
        self,
        *,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]],
        timeout: int,
    ) -> float:
        start = time.perf_counter()
        if not self._request_logging_enabled:
            return start
        params = self._truncate_payload(payload)
        self.logger.info(
            'tool_api: %s - "%s %s" params=%s timeout=%ss',
            self._netloc,
            method,
            path,
            params,
            timeout,
        )
        return start

    def _log_response(self, *, method: str, path: str, status: int, elapsed_s: float) -> None:
        if not self._request_logging_enabled:
            return
        self.logger.info(
            'tool_api: %s - "%s %s" %s elapsed_s=%.3f',
            self._netloc,
            method,
            path,
            status,
            elapsed_s,
        )

    def _log_error(self, *, method: str, path: str, elapsed_s: float, err: Exception) -> None:
        if not self._request_logging_enabled:
            return
        self.logger.warning(
            'tool_api: %s - "%s %s" error=%s elapsed_s=%.3f',
            self._netloc,
            method,
            path,
            type(err).__name__,
            elapsed_s,
        )

    @staticmethod
    def _extract_error(body: Any) -> tuple[str, Optional[Dict[str, Any]]]:
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                code = error.get("code")
                message = error.get("message") or "Tool API error."
                if code:
                    message = f"{code}: {message}"
                return message, error
            if error:
                return str(error), {"message": str(error)}
        return "Tool API error.", None


__all__ = ["AgentToolClient"]
