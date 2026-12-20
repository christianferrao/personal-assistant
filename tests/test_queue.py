from __future__ import annotations

import threading

from broco.queue import RequestQueue


def test_request_queue_serializes_requests() -> None:
    queue = RequestQueue()
    entered = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()
    events: list[str] = []

    def first() -> None:
        with queue.slot():
            events.append("first-enter")
            entered.set()
            release.wait(timeout=2)
            events.append("first-exit")

    def second() -> None:
        with queue.slot():
            events.append("second-enter")
            second_entered.set()

    first_thread = threading.Thread(target=first)
    first_thread.start()
    assert entered.wait(timeout=2)

    second_thread = threading.Thread(target=second)
    second_thread.start()
    assert not second_entered.wait(timeout=0.05)

    release.set()
    first_thread.join(timeout=2)
    second_thread.join(timeout=2)

    assert second_entered.is_set()
    assert events == ["first-enter", "first-exit", "second-enter"]
