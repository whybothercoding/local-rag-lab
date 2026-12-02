"""Running one question through the pipeline from a screen that can be redrawn at any moment.

Pressing a button starts a new run of the script while the old one may still be working, or after it was stopped
between two stages. So one lock per conversation: a question is run by one caller at a time, and a run found
unfinished is finished only once nobody else is working on it.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading
from collections.abc import Iterator
from typing import Any

from rag_lab.config import settings
from rag_lab.storage.checkpointer import review_lock

# Shown in place of an answer when a stage raised. The run is not repeated until the question is asked again.
FAILED_NOTICE = "This question could not be answered because of an error. Ask it again."

_LOCKS: dict[str, tuple[threading.Lock, int]] = {}
_GUARD = threading.Lock()


@contextmanager
def _lock(config: Any, timeout: float | None = None) -> Iterator[bool]:
    thread_id = config["configurable"]["thread_id"]
    with _GUARD:
        lock, waiters = _LOCKS.get(thread_id, (threading.Lock(), 0))
        _LOCKS[thread_id] = (lock, waiters + 1)
    acquired = False
    try:
        acquired = lock.acquire() if timeout is None else lock.acquire(timeout=timeout)
        yield acquired
    finally:
        if acquired:
            lock.release()
        with _GUARD:
            cur_lock, waiters = _LOCKS[thread_id]
            if waiters <= 1:
                _LOCKS.pop(thread_id, None)
            else:
                _LOCKS[thread_id] = (cur_lock, waiters - 1)


def unfinished(state: Any) -> bool:
    """Stopped between stages. A run waiting for a reviewer is not: it holds an interrupt."""
    return bool(state.next) and not any(task.interrupts for task in state.tasks)


def ask(engine: Any, inputs: dict[str, Any], config: Any) -> None:
    with _lock(config):
        for _ in engine.stream(inputs, config=config):
            pass


def decide(engine: Any, command: Any, config: Any) -> None:
    """Resume a held answer with a reviewer's decision, unless it has been decided meanwhile."""
    with _lock(config), review_lock():
        state = engine.get_state(config)
        if state.next == ("human_approval",) and not unfinished(state):
            for _ in engine.stream(command, config=config):
                pass


def still_held(engine: Any, config: Any) -> bool:
    """True while the answer waits for a reviewer: a decision that was refused leaves it waiting."""
    return bool(engine.get_state(config).next == ("human_approval",))


def finish(engine: Any, config: Any, turn_id: str) -> None:
    """Complete this question's run if it was stopped. Waits for a run still in progress, then looks again."""
    with _lock(config, timeout=settings.ollama_timeout_sec + 60) as acquired:
        if not acquired:
            return
        state = engine.get_state(config)
        if unfinished(state) and state.values.get("turn_id", "") == turn_id:
            for _ in engine.stream(None, config=config):
                pass
