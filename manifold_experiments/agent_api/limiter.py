from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Deque


class OverloadedError(RuntimeError):
    """Raised when the request queue times out."""


@dataclass
class _Waiter:
    future: asyncio.Future


class RequestLimiter:
    """FIFO concurrency limiter with a bounded wait queue."""

    def __init__(self, max_concurrent: int) -> None:
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be > 0")
        self._max = max_concurrent
        self._in_flight = 0
        self._queue: Deque[_Waiter] = deque()
        self._lock = asyncio.Lock()

    async def _acquire(self, timeout_s: float) -> None:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        waiter = _Waiter(future=fut)
        async with self._lock:
            self._queue.append(waiter)
            self._drain_queue_locked()
        try:
            await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            async with self._lock:
                if not fut.done():
                    try:
                        self._queue.remove(waiter)
                    except ValueError:
                        pass
            raise OverloadedError("request queue timeout") from exc

    async def _release(self) -> None:
        async with self._lock:
            if self._in_flight > 0:
                self._in_flight -= 1
            self._drain_queue_locked()

    def _drain_queue_locked(self) -> None:
        while self._in_flight < self._max and self._queue:
            waiter = self._queue.popleft()
            if waiter.future.done():
                continue
            self._in_flight += 1
            waiter.future.set_result(True)

    @asynccontextmanager
    async def slot(self, *, timeout_s: float):
        await self._acquire(timeout_s)
        try:
            yield
        finally:
            await self._release()
