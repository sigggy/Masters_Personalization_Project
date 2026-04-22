import logging
import time
from urllib.parse import urlsplit
from pathlib import Path
import requests
from requests.exceptions import Timeout, RequestException
from typing import Dict, Any, Optional, Sequence


class GPUWorkerTimeout(RuntimeError):
    """Raised when a GPU worker request times out."""

class GPUWorkerClient:
    """
    Client for one specific GPU LoRA worker.
    Matches the NEW backend API that stores adapter state on-device.
    """

    _file_handler: logging.Handler | None = None
    _file_handler_path: str | None = None

    def __init__(
        self,
        worker_url: str,
        *,
        request_logging_enabled: bool = True,
    ):
        self.worker_url = worker_url.rstrip("/")
        self.session = requests.Session()
        self.logger = logging.getLogger(__name__)
        self._netloc = urlsplit(self.worker_url).netloc or self.worker_url
        self._request_logging_enabled = request_logging_enabled
        # Reloading a model can be slow; use a longer timeout just for reloads.
        self._reload_timeout_s = 180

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

    def _truncate_value(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        if len(value) <= self._log_truncate_chars:
            return value
        return f"{value[:self._log_truncate_chars]}...(+{len(value) - self._log_truncate_chars} chars)"

    def _truncate_any(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._truncate_value(value)
        if isinstance(value, list):
            return [self._truncate_any(item) for item in value]
        if isinstance(value, dict):
            return {key: self._truncate_any(item) for key, item in value.items()}
        return value

    def _truncate_payload(self, payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if payload is None:
            return None
        truncated: Dict[str, Any] = {}
        for key, value in payload.items():
            if isinstance(value, str):
                truncated[key] = self._truncate_value(value)
                if key in {"prompt", "ground_truth", "fallback_prompt"}:
                    truncated[f"{key}_chars"] = len(value)
            else:
                truncated[key] = self._truncate_any(value)
        return truncated

    def _timeout_for_generate_batch(self, item_count: int) -> int:
        """Scale timeout with item count because larger batches still decode longer."""
        safe_count = max(1, int(item_count))
        base_timeout_s = 45
        per_item_timeout_s = 10
        max_timeout_s = 600
        timeout = base_timeout_s + per_item_timeout_s * (safe_count - 1)
        return min(timeout, max_timeout_s)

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
            'client: %s - "%s %s" params=%s timeout=%ss',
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
            'client: %s - "%s %s" %s elapsed_s=%.3f',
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
            'client: %s - "%s %s" error=%s elapsed_s=%.3f',
            self._netloc,
            method,
            path,
            type(err).__name__,
            elapsed_s,
        )

    @staticmethod
    def _extract_detail(resp: requests.Response) -> Any:
        try:
            data = resp.json()
        except ValueError:
            return (resp.text or "").strip() or None
        if isinstance(data, dict) and "detail" in data:
            return data["detail"]
        return data

    def _raise_for_status_with_detail(self, resp: requests.Response, *, prefix: str) -> None:
        if resp.ok:
            return
        detail = self._extract_detail(resp)
        raise RuntimeError(
            f"{prefix} failed: {resp.status_code} {resp.reason}. Detail: {detail}"
        )

    def _post(self, path: str, payload: dict, timeout: int = 45) -> Dict[str, Any]:
        start = self._log_request(method="POST", path=path, payload=payload, timeout=timeout)
        try:
            resp = self.session.post(f"{self.worker_url}{path}", json=payload, timeout=timeout)
            self._log_response(
                method="POST",
                path=path,
                status=resp.status_code,
                elapsed_s=time.perf_counter() - start,
            )
            self._raise_for_status_with_detail(resp, prefix=f"GPU worker {self.worker_url} {path}")
            return resp.json()
        except ValueError:
            raise RuntimeError(f"GPU worker {self.worker_url} returned non-JSON response.") from None
        except Timeout:
            self._log_error(
                method="POST",
                path=path,
                elapsed_s=time.perf_counter() - start,
                err=GPUWorkerTimeout("timeout"),
            )
            raise GPUWorkerTimeout(
                f"GPU worker {self.worker_url} timed out calling {path} (timeout={timeout}s)."
            ) from None
        except RequestException as e:
            self._log_error(
                method="POST",
                path=path,
                elapsed_s=time.perf_counter() - start,
                err=e,
            )
            raise RuntimeError(f"GPU worker {self.worker_url} request failed: {e}") from None

    def _post_with_timeout_retry(
        self,
        path: str,
        payload: dict,
        *,
        timeout: int = 45,
        retry_wait_s: float = 2.0,
    ) -> Dict[str, Any]:
        try:
            return self._post(path, payload, timeout=timeout)
        except GPUWorkerTimeout:
            self.logger.warning(
                'client: %s - "%s %s" retrying_after_timeout_s=%s',
                self._netloc,
                "POST",
                path,
                timeout,
            )
            time.sleep(retry_wait_s)
            return self._post(path, payload, timeout=timeout * 2)

    def _get(self, path: str, timeout: int = 20) -> Dict[str, Any]:
        start = self._log_request(method="GET", path=path, payload=None, timeout=timeout)
        try:
            resp = self.session.get(f"{self.worker_url}{path}", timeout=timeout)
            self._log_response(
                method="GET",
                path=path,
                status=resp.status_code,
                elapsed_s=time.perf_counter() - start,
            )
            self._raise_for_status_with_detail(resp, prefix=f"GPU worker {self.worker_url} {path}")
            return resp.json()
        except ValueError:
            raise RuntimeError(f"GPU worker {self.worker_url} returned non-JSON response.") from None
        except Timeout:
            self._log_error(
                method="GET",
                path=path,
                elapsed_s=time.perf_counter() - start,
                err=RuntimeError("timeout"),
            )
            raise RuntimeError(
                f"GPU worker {self.worker_url} timed out calling {path} (timeout={timeout}s)."
            ) from None
        except RequestException as e:
            self._log_error(
                method="GET",
                path=path,
                elapsed_s=time.perf_counter() - start,
                err=e,
            )
            raise RuntimeError(f"GPU worker {self.worker_url} request failed: {e}") from None

    def init_adapter(self, adapter_id: str) -> Dict[str, Any]:
        payload = {"adapter_id": adapter_id}
        data = self._post("/init_adapter", payload)
        if "adapter_id" not in data:
            raise RuntimeError(f"Invalid /init_adapter response: {data}")
        if data["adapter_id"] != adapter_id:
            raise RuntimeError(f"Worker responded with wrong adapter_id: {data}")
        return data

    def clear_adapter(self, adapter_id: str) -> Dict[str, Any]:
        payload = {"adapter_id": adapter_id}
        data = self._post("/clear_adapter", payload)
        if "adapter_id" not in data:
            raise RuntimeError(f"Invalid /clear_adapter response: {data}")
        if data["adapter_id"] != adapter_id:
            raise RuntimeError(f"Worker responded with wrong adapter_id during clear: {data}")
        return data

    def save_adapter_checkpoint(self, *, adapter_id: str, tag: str) -> Dict[str, Any]:
        payload = {"adapter_id": adapter_id, "tag": tag}
        data = self._post("/save_adapter_checkpoint", payload)
        if not isinstance(data, dict):
            raise RuntimeError(f"Invalid /save_adapter_checkpoint response: {data}")
        return data

    def load_adapter_checkpoint(self, *, adapter_id: str, tag: str) -> Dict[str, Any]:
        payload = {"adapter_id": adapter_id, "tag": tag}
        data = self._post("/load_adapter_checkpoint", payload)
        if not isinstance(data, dict):
            raise RuntimeError(f"Invalid /load_adapter_checkpoint response: {data}")
        return data

    def set_lora_scale(self, *, adapter_id: str, lambda_value: float) -> Dict[str, Any]:
        payload = {"adapter_id": adapter_id, "lambda_value": float(lambda_value)}
        data = self._post("/set_lora_scale", payload)
        if not isinstance(data, dict):
            raise RuntimeError(f"Invalid /set_lora_scale response: {data}")
        return data

    def bake_lora_scale(self, *, adapter_id: str, scale: float) -> Dict[str, Any]:
        payload = {"adapter_id": adapter_id, "scale": float(scale)}
        data = self._post("/adapter/bake_scale", payload)
        if not isinstance(data, dict):
            raise RuntimeError(f"Invalid /adapter/bake_scale response: {data}")
        return data

    def reload_adapter(self, params: Dict[str, Any]) -> Dict[str, Any]:
        data = self._post_with_timeout_retry(
            "/reload_adapter",
            params,
            timeout=self._reload_timeout_s,
        )
        if "ok" not in data:
            raise RuntimeError(f"Invalid /reload_adapter response: {data}")
        return data

    def generate(
        self,
        *,
        prompt: str,
        answer_choices: Sequence[str],
        adapter_id: str,
        use_adapter: bool = True,
        deterministic: bool = False,
    ) -> Dict[str, Any]:

        payload = {
            "prompt": prompt,
            "answer_choices": list(answer_choices),
            "adapter_id": adapter_id,
            "use_adapter": bool(use_adapter),
            "deterministic": bool(deterministic),
        }

        data = self._post_with_timeout_retry("/generate", payload)

        required = ["answer", "success", "attempts", "attempted_answers"]
        for key in required:
            if key not in data:
                raise RuntimeError(f"Malformed /generate response: {data}")
        if not isinstance(data["success"], bool):
            raise RuntimeError(f"/generate returned non-boolean success: {data}")
        if not isinstance(data["attempts"], int):
            raise RuntimeError(f"/generate returned non-integer attempts: {data}")
        if "token_usage" in data and data["token_usage"] is not None and not isinstance(
            data["token_usage"], dict
        ):
            raise RuntimeError(f"/generate returned malformed token_usage payload: {data}")

        return data

    def generate_batch(
        self,
        *,
        items: Sequence[Dict[str, Any]],
        adapter_id: str,
        use_adapter: bool = True,
        deterministic: bool = False,
    ) -> Sequence[Dict[str, Any]]:
        payload = {
            "items": list(items),
            "adapter_id": adapter_id,
            "use_adapter": bool(use_adapter),
            "deterministic": bool(deterministic),
        }
        timeout_s = self._timeout_for_generate_batch(len(payload["items"]))
        data = self._post_with_timeout_retry(
            "/generate_batch",
            payload,
            timeout=timeout_s,
        )
        if "results" not in data or not isinstance(data["results"], list):
            raise RuntimeError(f"Malformed /generate_batch response: {data}")
        results = data["results"]
        for item in results:
            if not isinstance(item, dict):
                raise RuntimeError(f"/generate_batch returned malformed item: {item}")
            required = ["item_id", "answer", "success", "attempts", "attempted_answers"]
            for key in required:
                if key not in item:
                    raise RuntimeError(f"/generate_batch item missing '{key}': {item}")
            if "token_usage" in item and item["token_usage"] is not None and not isinstance(
                item["token_usage"], dict
            ):
                raise RuntimeError(f"/generate_batch item returned malformed token_usage: {item}")
        return results

    def train_step(
        self,
        *,
        prompt: str,
        fallback_prompt: Optional[str] = None,
        ground_truth: str,
        adapter_id: str,
    ) -> Dict[str, Any]:

        payload = {
            "prompt": prompt,
            "ground_truth": ground_truth,
            "adapter_id": adapter_id,
        }
        if fallback_prompt is not None:
            payload["fallback_prompt"] = fallback_prompt

        data = self._post("/train_step", payload)
        if "adapter_id" not in data:
            raise RuntimeError(f"/train_step missing adapter_id: {data}")
        if data["adapter_id"] != adapter_id:
            raise RuntimeError(f"/train_step adapter_id mismatch: {data}")
        if "token_usage" in data and data["token_usage"] is not None and not isinstance(
            data["token_usage"], dict
        ):
            raise RuntimeError(f"/train_step returned malformed token_usage payload: {data}")
        return data

    def get_worker_config(self) -> Dict[str, Any]:
        data = self._get("/config")
        if "config" not in data or not isinstance(data["config"], dict):
            raise RuntimeError(f"Invalid /config response: {data}")
        return data["config"]

    def health(self) -> bool:
        try:
            data = self._get("/health", timeout=5)
            return data.get("status") == "ok"
        except Exception:
            return False
