import time
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from ai_security import agent_app, router
from test_agent import FakeModel


def answer(monkeypatch, guess, switch="1", searches=1):
    """Ask one question with separate default and fast models, and return who wrote the answer."""
    args = {"query": "x", "insurer": "HDFC ERGO", "plan": "not_in_list"}
    search = [AIMessage(content="", tool_calls=[{"name": "search_policy_documents", "id": "1", "args": args}])]
    default = FakeModel(messages=iter(search * searches + [AIMessage("default")]))
    fast = FakeModel(messages=iter([AIMessage("fast")]))
    monkeypatch.setenv("ROUTE_LONG_ANSWERS", switch)
    with patch.object(agent_app, "chat_model", side_effect=lambda model=None: fast if model else default), \
            patch.object(agent_app, "open_collection"), patch.object(router, "guess_length", side_effect=guess) as asked:
        pair = agent_app.get_agent.__wrapped__(guarded=False)
        with patch.object(agent_app, "get_agent", return_value=pair):
            return agent_app.ask("q"), asked.call_count


def broken(messages):
    raise TimeoutError


def slow(messages):
    time.sleep(1)
    return 2


@pytest.mark.parametrize("guess, writer", [(lambda m: 1.6, "fast"), (lambda m: 0.3, "default"),
                                           (broken, "default"), (slow, "default")])
def test_only_long_answers_use_the_fast_model(monkeypatch, guess, writer):
    assert answer(monkeypatch, guess) == (writer, 1)


def test_an_answer_without_a_search_uses_the_default(monkeypatch):
    assert answer(monkeypatch, lambda m: 2, searches=0) == ("default", 1)


def test_it_is_on_unless_switched_off(monkeypatch):
    monkeypatch.delenv("ROUTE_LONG_ANSWERS")
    assert router.switched_on()


def test_switched_off_never_asks_the_router(monkeypatch):
    assert answer(monkeypatch, lambda m: 2, switch="0") == ("default", 0)
