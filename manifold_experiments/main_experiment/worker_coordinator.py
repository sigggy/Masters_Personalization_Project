from __future__ import annotations

import queue
import threading
from typing import Any, Callable, Iterable, Sequence, Tuple

from sqlalchemy.orm import Session

from manifold_experiments.main_experiment.gpu_worker_client import GPUWorkerClient
from manifold_common.models import StrongUser as StrongUserModel


class WorkerCoordinator:
    """
    Orchestrates a fixed set of GPU workers pulling users from a shared queue.

    The coordinator owns the worker threads and loops; callers supply the
    per-user processing function and the callback that applies/logs results.
    """

    def __init__(
        self,
        *,
        clients: Sequence[GPUWorkerClient],
        session_factory: Callable[[], Session],
        log_func: Callable[..., Any],
        logger,
    ) -> None:
        self._clients = clients
        self._session_factory = session_factory
        self._log_func = log_func
        self._logger = logger

    def run(
        self,
        users: Iterable[Tuple[StrongUserModel, int]],
        process_user: Callable[[StrongUserModel, int, GPUWorkerClient, str, Session], Tuple[Any, Any, Any, Any]],
    ) -> None:
        user_queue: "queue.Queue[Tuple[StrongUserModel, int]]" = queue.Queue()
        for item in users:
            user_queue.put(item)

        threads: list[threading.Thread] = []

        def worker_loop(worker_idx: int, client: GPUWorkerClient) -> None:
            while True:
                try:
                    user_summary, list_index = user_queue.get(timeout=1)
                except queue.Empty:
                    return

                session = self._session_factory()
                adapter_id = f"user-{user_summary.user_id}"

                try:
                    client.init_adapter(adapter_id)
                    client.set_lora_scale(adapter_id=adapter_id, lambda_value=1.0)
                    metrics, round_records, user_payload, round_errors = process_user(
                        user_summary, list_index, client, adapter_id, session
                    )
                    self._log_func(
                        user_id=user_summary.user_id,
                        metrics=metrics,
                        round_records=round_records,
                        user_payload=user_payload,
                        round_errors=round_errors,
                        user_failed=None,
                    )
                except Exception as exc:
                    self._logger.exception(
                        "Worker %s failed while processing user %s (adapter %s): %s",
                        worker_idx,
                        user_summary.user_id,
                        adapter_id,
                        exc,
                    )
                    self._log_func(
                        user_id=user_summary.user_id,
                        metrics={"rounds": 0, "failed_rounds": 1, "methods": {}},
                        round_records=[],
                        user_payload=None,
                        round_errors=[],
                        user_failed={
                            "error_type": type(exc).__name__,
                            "reason": str(exc),
                        },
                    )
                finally:
                    try:
                        client.clear_adapter(adapter_id)
                    except Exception:
                        self._logger.warning("Failed to clear adapter %s on worker %s.", adapter_id, worker_idx)
                    session.close()
                    user_queue.task_done()

        for idx, client in enumerate(self._clients):
            thread = threading.Thread(target=worker_loop, args=(idx, client), daemon=True)
            thread.start()
            threads.append(thread)

        user_queue.join()
        for thread in threads:
            thread.join()


__all__ = ["WorkerCoordinator"]
