from __future__ import annotations

import json
import logging
import os
import re
import time
import unicodedata
from typing import Any, Dict, Mapping, Optional, Protocol, Sequence, Tuple

try:
    import requests
except ImportError:  # pragma: no cover - optional until HTTP providers used
    requests = None  # type: ignore[assignment]

from .models import AgentAction, AgentContext, AgentRequest


class AgentLLMClient(Protocol):
    def next_action(
        self,
        *,
        request: AgentRequest,
        context: AgentContext,
    ) -> AgentAction:
        ...

    def final_answer(
        self,
        *,
        request: AgentRequest,
        context: AgentContext,
    ) -> AgentAction:
        ...


class StubLLMClient:
    """Placeholder LLM client used until the real provider is wired in."""

    def next_action(
        self,
        *,
        request: AgentRequest,
        context: AgentContext,
    ) -> AgentAction:
        if context.tool_calls_made == 0 and request.metadata:
            tool_name, tool_args = self._select_tool(request.metadata)
            if tool_name:
                return AgentAction(kind="tool_call", tool_name=tool_name, tool_args=tool_args)
        return self.final_answer(request=request, context=context)

    def final_answer(
        self,
        *,
        request: AgentRequest,
        context: AgentContext,
    ) -> AgentAction:
        choice = request.answer_choices[0] if request.answer_choices else "UNKNOWN"
        return AgentAction(kind="final", answer=choice)

    def _select_tool(self, metadata: Mapping[str, object]) -> Tuple[Optional[str], dict]:
        if "user_id" in metadata:
            return (
                "get_user_bet_stats",
                {},
            )
        return (None, {})

class GeminiAgentClient:
    """Wrapper on Gemini generateContent for agent prompting."""

    _DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    _DEFAULT_RESPONSE_MIME_TYPE = "application/json"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        max_output_tokens: Optional[int] = None,
        timeout_s: int = 60,
    ) -> None:
        if not api_key:
            raise ValueError("GeminiAgentClient requires an API key.")
        if not model:
            raise ValueError("GeminiAgentClient requires a model name.")

        self._api_key = api_key
        self._model = model
        self._base_url = (base_url or self._DEFAULT_BASE_URL).rstrip("/")
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._timeout_s = timeout_s
        self._session = _require_requests().Session()

    @classmethod
    def from_env(cls, prefix: str = "GEMINI_") -> "GeminiAgentClient":
        api_key = os.getenv(f"{prefix}API_KEY")
        if not api_key:
            raise ValueError(f"{prefix}API_KEY is required for GeminiAgentClient.")
        model = os.getenv(f"{prefix}MODEL") or "gemini-2.5-pro"
        base_url = os.getenv(f"{prefix}BASE_URL")
        temperature = _float_env(f"{prefix}TEMPERATURE", 0.7)
        max_output_tokens = _int_env(f"{prefix}MAX_OUTPUT_TOKENS", None)
        timeout_s = _int_env(f"{prefix}TIMEOUT_S", 60) or 60
        return cls(
            api_key=api_key,
            model=model,
            base_url=base_url,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_s=timeout_s,
        )

    def next_action(
        self,
        *,
        request: AgentRequest,
        context: AgentContext,
    ) -> AgentAction:
        raw, token_usage = self._generate(request.prompt)
        return self._parse_action(raw, request.answer_choices, token_usage=token_usage)

    def final_answer(
        self,
        *,
        request: AgentRequest,
        context: AgentContext,
    ) -> AgentAction:
        raw, token_usage = self._generate(request.prompt)
        return self._parse_action(raw, request.answer_choices, token_usage=token_usage)

    def generate(self, prompt: str, *, max_tokens: Optional[int] = None) -> str:
        """Generate raw text using the same Gemini client configuration."""

        text, _ = self.generate_with_usage(prompt, max_tokens=max_tokens)
        return text

    def generate_with_usage(
        self,
        prompt: str,
        *,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Generate raw text and return provider token usage when available."""

        return self._generate_text(
            prompt,
            max_output_tokens=max_tokens if max_tokens is not None else self._max_output_tokens,
            response_mime_type=None,
            response_schema=None,
        )

    def _generate(self, prompt: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        return self._generate_text(
            prompt,
            max_output_tokens=self._max_output_tokens,
            response_mime_type=self._DEFAULT_RESPONSE_MIME_TYPE,
            response_schema=_agent_response_schema(),
        )

    def _generate_text(
        self,
        prompt: str,
        *,
        max_output_tokens: Optional[int],
        response_mime_type: Optional[str],
        response_schema: Optional[dict[str, Any]],
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        assert requests is not None
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self._temperature,
            },
        }
        if response_mime_type:
            payload["generationConfig"]["responseMimeType"] = response_mime_type
        if response_schema is not None:
            payload["generationConfig"]["responseSchema"] = response_schema
        if max_output_tokens is not None:
            payload["generationConfig"]["maxOutputTokens"] = max_output_tokens

        url = f"{self._base_url}/models/{self._model}:generateContent?key={self._api_key}"
        max_attempts = 3
        response = None
        for attempt in range(max_attempts):
            try:
                response = self._session.post(url, json=payload, timeout=self._timeout_s)
            except requests.exceptions.Timeout as exc:
                if attempt >= max_attempts - 1:
                    raise
                logging.getLogger(__name__).warning(
                    "Gemini request timed out (attempt %s/%s). Retrying.",
                    attempt + 1,
                    max_attempts,
                )
                time.sleep(1.0 * (attempt + 1))
                continue

            if response.status_code == 429 and attempt < max_attempts - 1:
                retry_delay_s = _extract_retry_delay_seconds(response, fallback_s=1.0 * (attempt + 1))
                logging.getLogger(__name__).warning(
                    "Gemini request hit quota/rate limit (attempt %s/%s). Retrying in %.2fs.",
                    attempt + 1,
                    max_attempts,
                    retry_delay_s,
                )
                time.sleep(retry_delay_s)
                response = None
                continue
            break

        if response is None:
            raise RuntimeError("Gemini request failed after retries.")
        if response.status_code >= 400:
            raise RuntimeError(f"Gemini error {response.status_code}: {response.text}")
        data = response.json()
        try:
            candidates = data.get("candidates") or []
            for candidate in candidates:
                finish_reason = str(candidate.get("finishReason") or "").strip().upper()
                if finish_reason == "MAX_TOKENS":
                    logging.getLogger(__name__).warning(
                        "Gemini response truncated due to MAX_TOKENS."
                    )
            content = candidates[0].get("content", {}) if candidates else {}
            parts = content.get("parts") or []
            for part in parts:
                if "text" in part:
                    return (
                        str(part["text"]).strip(),
                        _extract_token_usage_metadata(data),
                    )
            if "text" in content:
                return (
                    str(content["text"]).strip(),
                    _extract_token_usage_metadata(data),
                )
        except Exception as exc:
            raise RuntimeError(f"Unexpected Gemini response: {data}") from exc

        raise RuntimeError(f"Gemini returned no text content: {data}")

    def _parse_action(
        self,
        raw_text: str,
        answer_choices: Sequence[str],
        *,
        token_usage: Optional[Dict[str, Any]],
    ) -> AgentAction:
        raw = (raw_text or "").strip()
        if not raw:
            return AgentAction(kind="final", answer="", raw=raw_text, token_usage=token_usage)

        payload = _load_first_json(raw)
        if payload is None:
            for block in _json_blocks(raw):
                payload = _load_first_json(block)
                if payload is not None:
                    break

        if isinstance(payload, dict) and "tool_call" in payload:
            tool_call = payload.get("tool_call") or {}
            if isinstance(tool_call, dict):
                name = tool_call.get("name")
                args = tool_call.get("arguments") or {}
                if isinstance(args, str):
                    args = _load_first_json(args) or {}
                if not isinstance(args, dict):
                    args = {}
                return AgentAction(
                    kind="tool_call",
                    tool_name=str(name) if name is not None else None,
                    tool_args=args,
                    raw=raw_text,
                    token_usage=token_usage,
                )

        if isinstance(payload, dict) and "predicted_outcome" in payload:
            answer = payload.get("predicted_outcome")
            return AgentAction(
                kind="final",
                answer=str(answer).strip() if answer is not None else None,
                raw=raw_text,
                token_usage=token_usage,
            )

        normalized = _verify_response_text(raw_text, answer_choices)
        if normalized:
            return AgentAction(
                kind="final",
                answer=normalized,
                raw=raw_text,
                token_usage=token_usage,
            )

        # Fallback: return raw text as the answer (runner will validate)
        return AgentAction(kind="final", answer=raw, raw=raw_text, token_usage=token_usage)


def _require_requests():
    if requests is None:
        raise RuntimeError(
            "The 'requests' package is required for HTTP-based LLM providers. Install requests to continue."
        )
    return requests


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid float for {name}: {raw}") from exc


def _int_env(name: str, default: Optional[int]) -> Optional[int]:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid int for {name}: {raw}") from exc


_JSON_BLOCK_RE = re.compile(r"\{.*?\}", flags=re.DOTALL)


def _json_blocks(text: str) -> list[str]:
    return _JSON_BLOCK_RE.findall(text)


def _load_first_json(text: str) -> Optional[Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


_KEYWORD_REGEX = re.compile(
    r'predicted[\s_]*outcome\s*:\s*"([^"]+)"',
    flags=re.IGNORECASE | re.DOTALL,
)
_RETRY_DELAY_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)s\s*$", flags=re.IGNORECASE)


def _remove_emoji(text: str) -> str:
    cleaned = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in ("So", "Sk", "Mn"):
            continue
        cleaned.append(ch)
    return "".join(cleaned).strip()


def _clean_outcome(val: str) -> str:
    val = val.strip().strip('"').strip("'")
    val = _remove_emoji(val)
    try:
        val = bytes(val, "utf-8").decode("unicode_escape")
    except Exception:
        pass
    val = unicodedata.normalize("NFKD", val)
    return val.casefold()


def _normalize_allowed_choices(choices: Sequence[str]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for choice in choices:
        cleaned = _clean_outcome(str(choice))
        if cleaned and cleaned not in normalized:
            normalized[cleaned] = str(choice).strip()
    return normalized


def _verify_response_text(response_text: str, allowed_choices: Sequence[str]) -> Optional[str]:
    if not response_text or not response_text.strip():
        return None

    allowed_map = _normalize_allowed_choices(allowed_choices)
    if not allowed_map:
        return None

    text = response_text.strip()

    # 1) Try JSON anywhere in the response
    possible_json_blocks = re.findall(r"\{.*?\}", text, flags=re.DOTALL)
    for blk in possible_json_blocks:
        data = None
        try:
            data = json.loads(blk)
        except Exception:
            try:
                data = json.loads(bytes(blk, "utf-8").decode("unicode_escape"))
            except Exception:
                data = None
        if isinstance(data, dict) and "predicted_outcome" in data:
            outcome = _clean_outcome(str(data["predicted_outcome"]))
            if outcome in allowed_map:
                return allowed_map[outcome]

    # 2) Regex fallback
    match = _KEYWORD_REGEX.search(text)
    if match:
        outcome = _clean_outcome(match.group(1))
        if outcome in allowed_map:
            return allowed_map[outcome]

    return None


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


def _coerce_nonnegative_int(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _extract_token_usage_metadata(payload: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    usage_raw = payload.get("usageMetadata")
    if not isinstance(usage_raw, Mapping):
        return None

    input_tokens = _coerce_nonnegative_int(usage_raw.get("promptTokenCount"))
    output_tokens = _coerce_nonnegative_int(usage_raw.get("candidatesTokenCount"))
    total_tokens = _coerce_nonnegative_int(usage_raw.get("totalTokenCount"))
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


def _agent_response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "tool_call": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "string"},
                },
                "required": ["name", "arguments"],
            },
        },
        "required": ["tool_call"],
    }


__all__ = ["AgentLLMClient", "StubLLMClient", "GeminiAgentClient"]
