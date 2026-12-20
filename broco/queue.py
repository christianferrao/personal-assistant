"""In-process serialization of model requests."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager


class RequestQueue:
    """Allows one model request at a time; other callers wait for their turn."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @contextmanager
    def slot(self) -> Iterator[None]:
        with self._lock:
            yield


DEFAULT_REQUEST_QUEUE = RequestQueue()
