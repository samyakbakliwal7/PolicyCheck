import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from langchain_core.runnables import RunnableLambda

from ai_security import agent_app
from test_agent import chat, history  # noqa: F401  (chat is a fixture)


def test_everyone_gets_their_own_answer_from_one_event_loop(chat):  # noqa: F811
    loops = set()

    async def guardrail(inputs):
        loops.add(id(asyncio.get_running_loop()))
        await asyncio.sleep(0.05)
        return "answer to " + inputs["input"]
    questions = [f"question {n}" for n in range(60)]
    with patch.object(agent_app, "get_agent", return_value=(chat()[0], RunnableLambda(guardrail))), \
            ThreadPoolExecutor(20) as users:
        answers = list(users.map(agent_app.ask, questions))
    assert answers == [f"answer to {q}" for q in questions]
    assert len(loops) == 1


def test_a_stuck_question_is_abandoned_and_its_late_answer_forgotten(chat, monkeypatch, usage_file):  # noqa: F811
    graph, agent = chat("first", "too late")
    with patch.object(agent_app, "get_agent", return_value=(graph, agent)):
        agent_app.ask("one", thread_id="a")
    monkeypatch.setattr(agent_app, "MAX_WAIT", 0.1)
    slow = RunnableLambda(lambda inputs: time.sleep(0.4) or inputs) | agent
    with patch.object(agent_app, "get_agent", return_value=(graph, slow)):
        assert agent_app.reply("two", thread_id="a") == agent_app.FAILED
    time.sleep(0.6)
    assert history(graph, "a") == ["one", "first"]
    assert len(graph.checkpointer.storage) == 1  # only chat "a" is left
    assert json.loads(usage_file.read_text().splitlines()[-1])["status"] == "error"


def test_a_failure_is_a_plain_message_for_users_but_an_error_for_tests(chat):  # noqa: F811
    def crash(inputs):
        raise ValueError("secret detail")
    with patch.object(agent_app, "get_agent", return_value=(chat()[0], RunnableLambda(crash))):
        assert agent_app.reply("q") == agent_app.FAILED
        with pytest.raises(ValueError):
            agent_app.ask("q")
