"""
Chooses who writes the final answer: OpenRouter's fastest hosts (":nitro") for a long answer, the default for a short one.

Jev, a small model that only makes decisions, guesses the length from the user's messages. It runs while the input
guardrail does, so it adds no wait. If it fails or is late, the default is used. It makes no safety decisions.

Set ROUTE_LONG_ANSWERS=0 to turn it off.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar

import requests
from langchain.agents.middleware import wrap_model_call

from . import usage_log
from .llm import BASE_URL, KEY_NAME

ROUTER = "typesafe/jev-1.16"
LONG = 1.0  # the guess runs from 0 (short) to 2 (long)
QUESTION = {
    "type": "score",
    "instructions": "How long will a complete, well-cited answer to the newest message be?",
    "criteria": ["Short: one fact or a few lines",
                 "Medium: several points about one plan",
                 "Long: compares plans, or covers a claim dispute with policy terms and past cases"],
}
log = logging.getLogger("router")
_pool = ThreadPoolExecutor(8)
_guess = ContextVar("length_guess", default=None)


def switched_on():
    return os.environ.get("ROUTE_LONG_ANSWERS", "1").strip() != "0"


def guess_length(messages):
    """0 to 2. Only hosts that do not store the text may be used."""
    response = requests.post(f"{BASE_URL}/decisions", timeout=3,
                             headers={"Authorization": f"Bearer {os.environ[KEY_NAME]}"},
                             json=dict(model=ROUTER, state={"user_messages": messages}, questions={"length": QUESTION},
                                       provider={"zdr": True}))
    response.raise_for_status()
    return response.json()["answers"]["length"]["score"]


def start(messages):
    """Ask for the guess without waiting for it."""
    _guess.set(_pool.submit(guess_length, messages) if switched_on() else None)


def expects_long_answer():
    guess = _guess.get()
    if guess is None:
        return False
    try:
        return guess.result(timeout=0.2) >= LONG  # it has had the whole search to finish
    except Exception as error:
        log.warning("router unavailable (%s), using the default", type(error).__name__)
        usage_log.add(router_failures=1)
        return False


def use_fast_model(fast_model):
    """Agent middleware: once search results are in, a long answer is written by fast_model."""
    @wrap_model_call
    def choose(request, handler):
        if request.messages[-1].type == "tool" and expects_long_answer():
            usage_log.add(fast_calls=1)
            request = request.override(model=fast_model)
        return handler(request)
    return choose
