"""Lightweight wrapper for invoking local or hosted language models."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
import re
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

try:
    import requests
except ImportError:  # pragma: no cover - optional until HTTP providers used
    requests = None  # type: ignore[assignment]

_LOGGER = logging.getLogger(__name__)
_KEYWORD_REGEX = re.compile(
    r'predicted[\s_]*outcome\s*:\s*"([^"]+)"',
    flags=re.IGNORECASE | re.DOTALL,
)
_RETRY_DELAY_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)s\s*$", flags=re.IGNORECASE)


def _require_requests():
    if requests is None:
        raise RuntimeError("The 'requests' package is required for HTTP-based LLM providers. Install requests to continue.")
    return requests


class LLMError(RuntimeError):
    """Raised when an LLM provider returns an error response."""


@dataclass
class LLMConfig:
    """Configuration for instantiating an LLM client."""

    provider: str
    model: str
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    device: Optional[str] = None
    max_retries: int = 2
    retry_delay: float = 1.0

    @classmethod
    def from_env(cls, prefix: str = "LLM_") -> "LLMConfig":
        """Create configuration from environment variables (e.g., LLM_PROVIDER)."""

        def _float(name: str, default: Optional[float]) -> Optional[float]:
            raw = os.getenv(name)
            if raw is None:
                return default
            try:
                return float(raw)
            except ValueError as exc:
                raise ValueError(f"Invalid float for {name}: {raw}") from exc

        def _int(name: str, default: Optional[int]) -> Optional[int]:
            raw = os.getenv(name)
            if raw is None:
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise ValueError(f"Invalid int for {name}: {raw}") from exc

        provider_raw = os.getenv(f"{prefix}PROVIDER")
        if not provider_raw:
            raise ValueError(f"{prefix}PROVIDER is required")
        provider = provider_raw.strip().lower()
        if not provider:
            raise ValueError(f"{prefix}PROVIDER is required")

        model_raw = os.getenv(f"{prefix}MODEL")
        if not model_raw:
            raise ValueError(f"{prefix}MODEL is required")
        model = model_raw.strip()
        if not model:
            raise ValueError(f"{prefix}MODEL is required")

        base_url_raw = os.getenv(f"{prefix}BASE_URL")
        base_url = None
        if base_url_raw:
            base_url = base_url_raw.strip()
            if not base_url:
                base_url = None

        return cls(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=os.getenv(f"{prefix}API_KEY"),
            temperature=_float(f"{prefix}TEMPERATURE", 0.7) or 0.7,
            max_tokens=_int(f"{prefix}MAX_TOKENS", None),
            device=os.getenv(f"{prefix}DEVICE"),
            max_retries=_int(f"{prefix}MAX_RETRIES", 2) or 0,
            retry_delay=_float(f"{prefix}RETRY_DELAY", 1.0) or 0.0,
        )


class BaseLLMClient:
    """Abstract interface implemented by provider-specific clients."""

    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str],
        temperature: float,
        max_tokens: Optional[int],
        **kwargs: Any,
    ) -> str:
        raise NotImplementedError


class OpenAIChatClient(BaseLLMClient):
    """Wrapper around OpenAI-compatible chat completions."""

    def __init__(self, config: LLMConfig) -> None:
        if not config.api_key:
            raise ValueError("OpenAI provider requires api_key")
        self._model = config.model
        self._api_key = config.api_key
        self._base_url = (config.base_url or "https://api.openai.com/v1").rstrip("/")

    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str],
        temperature: float,
        max_tokens: Optional[int],
        **_: Any,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        http = _require_requests()
        response = http.post(
            f"{self._base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=60,
        )
        if response.status_code >= 400:
            raise LLMError(f"OpenAI error {response.status_code}: {response.text}")

        data = response.json()
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as exc:
            raise LLMError(f"Unexpected OpenAI response: {data}") from exc


class OllamaClient(BaseLLMClient):
    """Wrapper for a local Ollama instance."""

    def __init__(self, config: LLMConfig) -> None:
        base = config.base_url or "http://127.0.0.1:11434"
        self._base_url = base.rstrip("/")
        self._model = config.model

    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str],
        temperature: float,
        max_tokens: Optional[int],
        **kwargs: Any,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }
        if system:
            payload["system"] = system
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        if "format" in kwargs and kwargs["format"] is not None:
            payload["format"] = kwargs["format"]

        http = _require_requests()
        response = http.post(
            f"{self._base_url}/api/generate",
            json=payload,
            timeout=60,
        )
        if response.status_code >= 400:
            raise LLMError(f"Ollama error {response.status_code}: {response.text}")

        data = response.json()
        content = data.get("response", "")
        if not isinstance(content, str):
            raise LLMError(f"Unexpected Ollama response: {data}")
        return content.strip()


class HuggingFaceClient(BaseLLMClient):
    """Wrapper using transformers.pipeline for local models."""

    def __init__(self, config: LLMConfig) -> None:
        try:
            from transformers import pipeline  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "transformers is required for HuggingFace provider. "
                "Install it with `pip install transformers accelerate`."
            ) from exc

        task = "text-generation"
        self._pipeline = pipeline(
            task,
            model=config.model,
            device=config.device,
        )

    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str],
        temperature: float,
        max_tokens: Optional[int],
        **kwargs: Any,
    ) -> str:
        text = prompt if not system else f"{system}\n\n{prompt}"
        options: Dict[str, Any] = {
            "temperature": temperature,
            "do_sample": True,
        }
        if max_tokens is not None:
            options["max_new_tokens"] = max_tokens
        options.update(kwargs)

        outputs = self._pipeline(text, **options)
        if not outputs:
            raise LLMError("HuggingFace pipeline returned no output")
        generated = outputs[0].get("generated_text", "")
        return generated[len(text) :].strip() if generated.startswith(text) else generated.strip()


class GeminiOutcomeClient:
    """
    Minimal client for Gemini's generateContent endpoint that mirrors the outcome
    verification logic used by the GPU worker. Intended for quick baseline tests.
    """

    _DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    _DEFAULT_TEMPERATURE = 0.7
    _DEFAULT_MAX_OUTPUT_TOKENS: Optional[int] = None
    _DEFAULT_MAX_ATTEMPTS = 3
    _DEFAULT_EST_CHARS_PER_TOKEN = 4

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: Optional[str] = None,
        est_chars_per_token: int = _DEFAULT_EST_CHARS_PER_TOKEN,
    ) -> None:
        if not api_key:
            raise ValueError("GeminiOutcomeClient requires an API key.")
        if not model:
            raise ValueError("GeminiOutcomeClient requires a model name.")
        if est_chars_per_token <= 0:
            raise ValueError("GeminiOutcomeClient est_chars_per_token must be greater than zero.")

        self._api_key = api_key
        self._model = model
        self._base_url = (base_url or self._DEFAULT_BASE_URL).rstrip("/")
        self._temperature = self._DEFAULT_TEMPERATURE
        self._max_output_tokens = self._DEFAULT_MAX_OUTPUT_TOKENS
        self._max_attempts = self._DEFAULT_MAX_ATTEMPTS
        self._est_chars_per_token = int(est_chars_per_token)
        self._session = _require_requests().Session()

    @classmethod
    def from_env(
        cls,
        prefix: str = "GEMINI_",
        *,
        est_chars_per_token: Optional[int] = None,
    ) -> "GeminiOutcomeClient":
        api_key = os.getenv(f"{prefix}API_KEY")
        if not api_key:
            raise ValueError(f"{prefix}API_KEY is required for GeminiOutcomeClient.")

        model = os.getenv(f"{prefix}MODEL") or "gemini-3-pro-preview"
        resolved_est_chars = est_chars_per_token
        if resolved_est_chars is None:
            raw = os.getenv(f"{prefix}EST_CHARS_PER_TOKEN")
            if raw is None or raw.strip() == "":
                resolved_est_chars = cls._DEFAULT_EST_CHARS_PER_TOKEN
            else:
                try:
                    resolved_est_chars = int(raw.strip())
                except ValueError as exc:
                    raise ValueError(f"Invalid int for {prefix}EST_CHARS_PER_TOKEN: {raw}") from exc
        return cls(
            api_key=api_key,
            model=model,
            est_chars_per_token=resolved_est_chars,
        )

    def generate_outcome(self, prompt: str, answer_choices: Sequence[str]) -> Dict[str, Any]:
        allowed_choices = self._ensure_allowed_choices(answer_choices)
        attempted_answers: list[str] = []
        answer = ""
        success = False
        input_tokens_total = 0
        output_tokens_total = 0
        calls = 0
        estimated_calls = 0

        for _ in range(self._max_attempts):
            raw_answer, usage = self._generate_raw(prompt)
            attempted_answers.append(raw_answer)
            calls += 1
            if usage is None:
                usage = self._estimate_token_usage(prompt=prompt, answer=raw_answer)
                estimated_calls += 1
            else:
                estimated_calls += int(usage.get("estimated_calls", 0))
            input_tokens_total += int(usage.get("input_tokens", 0))
            output_tokens_total += int(usage.get("output_tokens", 0))
            normalized = self._verify_response_text(raw_answer, allowed_choices)
            if normalized:
                answer = normalized
                success = True
                break

        total_tokens = int(input_tokens_total + output_tokens_total)
        if estimated_calls <= 0:
            source = "exact"
        elif estimated_calls >= calls:
            source = "estimated"
        else:
            source = "mixed"
        return {
            "answer": answer,
            "success": success,
            "attempts": len(attempted_answers),
            "attempted_answers": attempted_answers,
            "token_usage": {
                "input_tokens": int(input_tokens_total),
                "output_tokens": int(output_tokens_total),
                "total_tokens": total_tokens,
                "calls": int(calls),
                "estimated_calls": int(min(max(estimated_calls, 0), calls)),
                "source": source,
            },
        }

    def _generate_raw(self, prompt: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        payload: Dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self._temperature,
            },
        }
        if self._max_output_tokens is not None:
            payload["generationConfig"]["maxOutputTokens"] = self._max_output_tokens

        assert requests is not None
        url = f"{self._base_url}/models/{self._model}:generateContent?key={self._api_key}"
        max_attempts = 3
        response = None
        for attempt in range(max_attempts):
            try:
                response = self._session.post(url, json=payload, timeout=60)
            except requests.exceptions.Timeout:
                if attempt >= max_attempts - 1:
                    raise
                _LOGGER.warning(
                    "Gemini baseline request timed out (attempt %s/%s). Retrying.",
                    attempt + 1,
                    max_attempts,
                )
                time.sleep(1.0 * (attempt + 1))
                continue
            if response.status_code == 429 and attempt < max_attempts - 1:
                retry_delay_s = _extract_retry_delay_seconds(response, fallback_s=1.0 * (attempt + 1))
                _LOGGER.warning(
                    "Gemini baseline request hit quota/rate limit (attempt %s/%s). Retrying in %.2fs.",
                    attempt + 1,
                    max_attempts,
                    retry_delay_s,
                )
                time.sleep(retry_delay_s)
                response = None
                continue
            break
        if response is None:
            raise LLMError("Gemini baseline request failed after retries.")
        if response.status_code >= 400:
            raise LLMError(f"Gemini error {response.status_code}: {response.text}")

        data = response.json()
        try:
            candidates = data.get("candidates") or []
            content = candidates[0].get("content", {}) if candidates else {}
            parts = content.get("parts") or []
            for part in parts:
                if "text" in part:
                    return (
                        str(part["text"]).strip(),
                        self._extract_usage_metadata(data),
                    )
            # Fallback: some responses may inline text under 'content'
            if "text" in content:
                return (
                    str(content["text"]).strip(),
                    self._extract_usage_metadata(data),
                )
        except Exception as exc:
            raise LLMError(f"Unexpected Gemini response: {data}") from exc

        raise LLMError(f"Gemini returned no text content: {data}")

    def _estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        return max(1, len(text) // self._est_chars_per_token)

    def _estimate_token_usage(self, *, prompt: str, answer: str) -> Dict[str, Any]:
        input_tokens = self._estimate_tokens(prompt)
        output_tokens = self._estimate_tokens(answer)
        return {
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "total_tokens": int(input_tokens + output_tokens),
            "calls": 1,
            "estimated_calls": 1,
            "source": "estimated",
        }

    @staticmethod
    def _coerce_nonnegative_int(value: Any) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return 0
        return max(0, parsed)

    def _extract_usage_metadata(self, payload: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        usage_raw = payload.get("usageMetadata")
        if not isinstance(usage_raw, Mapping):
            return None

        input_tokens = self._coerce_nonnegative_int(usage_raw.get("promptTokenCount"))
        output_tokens = self._coerce_nonnegative_int(usage_raw.get("candidatesTokenCount"))
        total_tokens = self._coerce_nonnegative_int(usage_raw.get("totalTokenCount"))
        if total_tokens <= 0:
            total_tokens = input_tokens + output_tokens

        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": int(total_tokens),
            "calls": 1,
            "estimated_calls": 0,
            "source": "exact",
        }

    def _ensure_allowed_choices(self, raw_choices: Sequence[str]) -> set[str]:
        allowed: set[str] = set()
        for choice in raw_choices:
            trimmed = choice.strip()
            if trimmed:
                allowed.add(self._clean_outcome(trimmed))
        if not allowed:
            raise LLMError("answer_choices must contain at least one value.")
        return allowed

    def _clean_outcome(self, val: str) -> str:
        val = val.strip()
        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
            val = val[1:-1]
        val = val.replace('\\"', "").replace("\\'", "")
        return val.strip().upper()

    def _verify_response_text(self, response_text: str, allowed_choices: set[str]) -> Optional[str]:
        if not response_text or not str(response_text).strip():
            return None

        text = str(response_text).strip()

        # 1) Try JSON anywhere in the response
        possible_json_blocks = re.findall(r"\{.*?\}", text, flags=re.DOTALL)
        for blk in possible_json_blocks:
            try:
                decoded_blk = blk.encode("utf-8").decode("unicode_escape")
                data = json.loads(decoded_blk)
                if isinstance(data, dict) and "predicted_outcome" in data:
                    outcome = self._clean_outcome(str(data["predicted_outcome"]))
                    if outcome in allowed_choices:
                        return outcome
            except Exception:
                continue

        # 2) Regex fallback
        match = _KEYWORD_REGEX.search(text)
        if match:
            outcome = self._clean_outcome(match.group(1))
            if outcome in allowed_choices:
                return outcome

        return None


class LLM:
    """Facade that chooses a provider-specific implementation."""

    def __init__(self, config: LLMConfig) -> None:
        self._config = config
        provider = config.provider.lower()
        if provider in {"openai", "azure_openai"}:
            self._client: BaseLLMClient = OpenAIChatClient(config)
        elif provider == "ollama":
            self._client = OllamaClient(config)
        elif provider in {"huggingface", "hf"}:
            self._client = HuggingFaceClient(config)
        else:
            raise ValueError(f"Unsupported provider '{config.provider}'")

    @classmethod
    def from_env(cls, prefix: str = "LLM_") -> "LLM":
        """Instantiate directly from environment variables."""

        return cls(LLMConfig.from_env(prefix=prefix))

    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        """Generate text given a prompt."""

        temp = temperature if temperature is not None else self._config.temperature
        limit = max_tokens if max_tokens is not None else self._config.max_tokens
        attempts = max(0, int(getattr(self._config, "llm_max_retries", self._config.max_retries)))
        delay = max(0.0, float(getattr(self._config, "llm_retry_delay", self._config.retry_delay)))

        for attempt in range(attempts + 1):
            try:
                return self._client.generate(
                    prompt,
                    system=system,
                    temperature=temp,
                    max_tokens=limit,
                    **kwargs,
                )
            except LLMError as exc:
                if attempt >= attempts:
                    raise

                _LOGGER.warning(
                    "LLM call failed (attempt %s/%s): %s",
                    attempt + 1,
                    attempts + 1,
                    exc,
                )
                if delay > 0:
                    time.sleep(delay * (attempt + 1))
            except Exception as exc:  # pragma: no cover - defensive transport handling
                if requests is None or not isinstance(exc, requests.RequestException):
                    raise
                if attempt >= attempts:
                    raise LLMError(f"LLM transport error: {exc}") from exc
                _LOGGER.warning(
                    "LLM transport failed (attempt %s/%s): %s",
                    attempt + 1,
                    attempts + 1,
                    exc,
                )
                if delay > 0:
                    time.sleep(delay * (attempt + 1))

        # Should never reach here because loop either returns or raises.
        raise LLMError("LLM generate call failed without returning a response")


def _parse_retry_delay_seconds(raw: Any) -> Optional[float]:
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    if not isinstance(raw, str):
        return None
    match = _RETRY_DELAY_RE.match(raw.strip())
    if not match:
        return None
    try:
        return max(0.0, float(match.group(1)))
    except ValueError:
        return None


def _extract_retry_delay_seconds(response: Any, *, fallback_s: float) -> float:
    delay = None
    retry_after = getattr(response, "headers", {}).get("Retry-After")
    try:
        if retry_after is not None:
            delay = max(0.0, float(retry_after))
    except (TypeError, ValueError):
        delay = None

    if delay is None:
        try:
            payload = response.json()
        except Exception:
            payload = None
        if isinstance(payload, Mapping):
            error = payload.get("error")
            if isinstance(error, Mapping):
                details = error.get("details")
                if isinstance(details, list):
                    for detail in details:
                        if not isinstance(detail, Mapping):
                            continue
                        candidate = _parse_retry_delay_seconds(detail.get("retryDelay"))
                        if candidate is not None:
                            delay = candidate
                            break

    if delay is None:
        return max(0.0, fallback_s)
    return delay
