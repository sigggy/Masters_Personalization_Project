from __future__ import annotations

import re
import threading
from collections import defaultdict
from pathlib import Path
from typing import Mapping

try:
    from torch.utils.tensorboard import SummaryWriter as _SummaryWriter
except ImportError:
    _SummaryWriter = None

if _SummaryWriter is None:
    try:
        from tensorboardX import SummaryWriter as _SummaryWriter
    except ImportError:
        _SummaryWriter = None


_SAFE_TAG = re.compile(r"[^A-Za-z0-9_.-]")


def _sanitize_tag(value: str) -> str:
    trimmed = value.strip()
    if not trimmed:
        return "unknown"
    return _SAFE_TAG.sub("_", trimmed)


class PersistentTensorboardLogger:
    """Thread-safe scalar logging for persistent-training runs."""

    def __init__(
        self,
        *,
        log_dir: str | Path,
        enabled: bool,
        flush_secs: int,
    ) -> None:
        self.log_dir = Path(log_dir).expanduser().resolve()
        self._enabled = enabled
        self._lock = threading.Lock()
        self._failure_count = 0
        self._user_failure_counts: dict[str, int] = defaultdict(int)
        self._writer = None
        if not self._enabled:
            return
        if flush_secs < 1:
            raise RuntimeError("tensorboard_flush_secs must be >= 1 when TensorBoard is enabled.")
        if _SummaryWriter is None:
            raise RuntimeError(
                "TensorBoard logging is enabled, but no SummaryWriter is available. "
                "Install `torch` or `tensorboardX` in the experiment environment."
            )
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = _SummaryWriter(str(self.log_dir), flush_secs=flush_secs)

    def log_epoch_validation(
        self,
        *,
        user_id: str,
        epoch_index: int,
        lambda_metrics: Mapping[float, float],
        lambda_star: float,
        val_star: float,
        train_count: int,
        val_count: int,
        improved: bool,
    ) -> None:
        if not self._enabled:
            return
        user_tag = _sanitize_tag(user_id)
        step = int(epoch_index)
        with self._lock:
            writer = self._require_writer()
            for lambda_value, metric in sorted(lambda_metrics.items()):
                lambda_tag = f"lambda_{float(lambda_value):.2f}"
                writer.add_scalar(
                    f"users/{user_tag}/validation_accuracy/{lambda_tag}",
                    float(metric),
                    step,
                )
            writer.add_scalar(
                f"users/{user_tag}/validation_accuracy/best",
                float(val_star),
                step,
            )
            writer.add_scalar(
                f"users/{user_tag}/validation/lambda_star",
                float(lambda_star),
                step,
            )
            writer.add_scalar(
                f"users/{user_tag}/validation/improved",
                1.0 if improved else 0.0,
                step,
            )
            writer.add_scalar(
                f"users/{user_tag}/counts/train_examples",
                float(train_count),
                step,
            )
            writer.add_scalar(
                f"users/{user_tag}/counts/val_examples",
                float(val_count),
                step,
            )

    def log_phase_duration(
        self,
        *,
        user_id: str,
        epoch_index: int,
        phase: str,
        duration_seconds: float,
    ) -> None:
        if not self._enabled:
            return
        user_tag = _sanitize_tag(user_id)
        phase_tag = _sanitize_tag(phase)
        with self._lock:
            writer = self._require_writer()
            writer.add_scalar(
                f"users/{user_tag}/phase_seconds/{phase_tag}",
                float(duration_seconds),
                int(epoch_index),
            )

    def log_failure(self, *, user_id: str, epoch_index: int) -> None:
        if not self._enabled:
            return
        user_tag = _sanitize_tag(user_id)
        with self._lock:
            writer = self._require_writer()
            self._failure_count += 1
            self._user_failure_counts[user_tag] += 1
            writer.add_scalar("run/failures_total", float(self._failure_count), self._failure_count)
            writer.add_scalar(
                f"users/{user_tag}/failures_total",
                float(self._user_failure_counts[user_tag]),
                int(epoch_index),
            )

    def close(self) -> None:
        if not self._enabled:
            return
        with self._lock:
            writer = self._writer
            self._writer = None
            if writer is None:
                return
            writer.flush()
            writer.close()

    def _require_writer(self):
        if self._writer is None:
            raise RuntimeError("TensorBoard writer is not initialized.")
        return self._writer


__all__ = ["PersistentTensorboardLogger"]
