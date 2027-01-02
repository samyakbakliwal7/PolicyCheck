"""
One line per question in logs/usage.jsonl: how long each step took, tokens, cost and errors.

It never stores the question, the answer, the search words or the chat id, because they can reveal health details.
"cost" covers the main model only. The guardrail library does not report what its checks cost.
"""

import json
import logging
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

from langchain_core.callbacks import BaseCallbackHandler

from .paths import PROJECT_ROOT

LOG_FILE = PROJECT_ROOT / "logs" / "usage.jsonl"
log = logging.getLogger("usage_log")
_current = ContextVar("usage_record", default=None)
_writing = threading.Lock()


class Record(BaseCallbackHandler):
    """Collects the numbers for one question. Also given to LangGraph, which calls it around each model call."""

    def __init__(self, **facts):
        self.began = time.perf_counter()
        self.facts = dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), **facts)
        self.counts = dict(model_calls=0, searches=0, results_checked=0, results_withheld=0, rerank_failures=0,
                           fast_calls=0, router_failures=0,
                           input_tokens=0, output_tokens=0, cost=0.0)
        self.steps = []
        self.saved = False
        self.model_started = {}
        self.lock = threading.Lock()  # searches run at the same time

    def now(self):
        return time.perf_counter() - self.began

    def add(self, **amounts):
        with self.lock:
            for name, amount in amounts.items():
                self.counts[name] += amount

    def add_step(self, name, start):
        with self.lock:
            self.steps.append(dict(step=name, start=round(start, 3), seconds=round(self.now() - start, 3)))

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.model_started[run_id] = self.now()

    def on_llm_end(self, response, *, run_id, **kwargs):
        self.add_step("model", self.model_started.pop(run_id))
        message = response.generations[0][0].message
        usage = message.usage_metadata or {}
        self.add(model_calls=1, input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
                 cost=(message.response_metadata.get("token_usage") or {}).get("cost") or 0)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.add_step("model (failed)", self.model_started.pop(run_id))
        self.add(model_calls=1)

    def save(self, status, error=None):
        self.saved = True
        line = dict(self.facts, status=status, error=type(error).__name__ if error else None,
                    seconds=round(self.now(), 3), **self.counts, steps=self.steps)
        try:
            with _writing:
                LOG_FILE.parent.mkdir(exist_ok=True)
                with LOG_FILE.open("a") as file:
                    file.write(json.dumps(line) + "\n")
        except OSError as problem:  # a full disk must not cost the user their answer
            log.warning("usage not logged: %s", problem)


def start(**facts):
    """Begin a question. step() and add() write to its record, here and in the threads started from here."""
    record = Record(**facts)
    _current.set(record)
    return record


def current():
    return _current.get()


@contextmanager
def step(name):
    """Time a block of code. Does nothing outside a question."""
    record = _current.get()
    start = record.now() if record else 0
    try:
        yield
    finally:
        if record:
            record.add_step(name, start)


def add(**amounts):
    record = _current.get()
    if record:
        record.add(**amounts)
