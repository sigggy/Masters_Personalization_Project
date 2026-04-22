from __future__ import annotations

import json
import logging
import os
import re
import time
import unicodedata
from typing import Optional

_KEYWORD_REGEX = re.compile(
    r'predicted[\s_]*outcome\s*:\s*"([^"]+)"',
    flags=re.IGNORECASE | re.DOTALL,
)


def remove_emoji(text: str) -> str:
    cleaned = []
    for ch in text:
        cat = unicodedata.category(ch)
        # Remove emoji and variation selectors
        if cat in ("So", "Sk", "Mn"):
            continue
        cleaned.append(ch)
    return "".join(cleaned).strip()


def _clean_outcome(val: str) -> str:
    val = val.strip().strip('"').strip("'")
    val = remove_emoji(val)
    try:
        val = bytes(val, "utf-8").decode("unicode_escape")
    except Exception:
        pass
    val = unicodedata.normalize("NFKD", val)
    return val.casefold()


def _verify_response_text(response_text: str, allowed_choices):
    if not response_text or not response_text.strip():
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
            if outcome in allowed_choices:
                return outcome

    # 2) Regex fallback
    match = _KEYWORD_REGEX.search(text)
    if match:
        outcome = _clean_outcome(match.group(1))
        if outcome in allowed_choices:
            return outcome

    return None


def _log_generate_failure(
    *,
    prompt: str,
    answer_choices: list[str],
    attempted_answers: list[Optional[str]],
    adapter_id: str,
    use_adapter: bool,
    log_path: Optional[str],
) -> None:
    if not log_path:
        return
    truncated_prompt = prompt[:1000]
    payload = {
        "event": "generate_failure",
        "timestamp": time.time(),
        "prompt": truncated_prompt,
        "answer_choices": answer_choices,
        "attempted_answers": attempted_answers,
        "adapter_id": adapter_id,
        "use_adapter": use_adapter,
    }
    try:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, indent=2))
            fh.write(os.linesep)
    except Exception:
        logging.warning("Failed to write generate failure log to %s", log_path)


__all__ = [
    "remove_emoji",
    "_clean_outcome",
    "_verify_response_text",
    "_log_generate_failure",
]
