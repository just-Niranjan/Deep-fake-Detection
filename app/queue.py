"""One GPU worker, a bounded queue, and a small result cache."""

from __future__ import annotations

import queue
import threading
from collections import OrderedDict
from typing import Any, Callable


class QueueFull(RuntimeError):
    """The inference queue is at its cap."""


class QueueTimeout(TimeoutError):
    """The inference job did not finish in time."""


class GpuQueue:
    """At most ``max_pending`` jobs waiting or running. One worker thread."""

    def __init__(self, fn: Callable[..., Any], max_pending: int = 8, timeout_s: float = 30.0) -> None:
        self._fn = fn
        self._timeout = float(timeout_s)
        self._slots = threading.Semaphore(max_pending)
        self._q: queue.Queue = queue.Queue()
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="dinomac-infer", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            fn, args, kwargs, slot = item
            try:
                slot["result"] = fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 — stored and re-raised in the caller
                slot["error"] = exc
            finally:
                slot["event"].set()
                self._slots.release()

    def submit(self, *args: Any, **kwargs: Any) -> Any:
        if self._stop:
            raise RuntimeError("inference queue is stopped")
        if not self._slots.acquire(blocking=False):
            raise QueueFull("inference queue is full")
        slot: dict[str, Any] = {"event": threading.Event(), "result": None, "error": None}
        self._q.put((self._fn, args, kwargs, slot))
        if not slot["event"].wait(self._timeout):
            raise QueueTimeout(f"inference exceeded {self._timeout:.0f}s")
        if slot["error"] is not None:
            raise slot["error"]
        return slot["result"]

    def close(self) -> None:
        self._stop = True
        self._q.put(None)


class ResultCache:
    def __init__(self, capacity: int = 64) -> None:
        self.capacity = int(capacity)
        self._data: OrderedDict[tuple, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple) -> Any | None:
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key]

    def put(self, key: tuple, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.capacity:
                self._data.popitem(last=False)
