import json
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from ai_security import agent_app
from test_agent import REFUSAL, chat  # noqa: F401  (chat is a fixture)


def ask(pair, question="my secret illness"):
    with patch.object(agent_app, "get_agent", return_value=pair):
        return agent_app.ask(question, guarded=False)


def lines(usage_file):
    return [json.loads(line) for line in usage_file.read_text().splitlines()]


def test_numbers_are_logged_but_never_the_text(chat, usage_file):  # noqa: F811
    search = AIMessage(content="", tool_calls=[{"name": "search_policy_documents", "id": "1", "args": {
        "query": "secret query", "insurer": "HDFC ERGO", "plan": "not_in_list"}}])
    answer = AIMessage(content="secret answer", response_metadata={"token_usage": {"cost": 0.5}},
                       usage_metadata=dict(input_tokens=10, output_tokens=3, total_tokens=13))
    ask(chat(search, answer))
    line, = lines(usage_file)
    assert (line["status"], line["model_calls"], line["searches"]) == ("answered", 2, 1)
    assert (line["input_tokens"], line["output_tokens"], line["cost"]) == (10, 3, 0.5)
    assert [s["step"] for s in line["steps"]] == ["model", "model", "agent"]
    assert "secret" not in usage_file.read_text()


def test_refusals_and_errors_are_logged(chat, usage_file):  # noqa: F811
    graph, agent = chat("bad answer", "unused")
    ask((graph, agent | RunnableLambda(lambda text: {"output": REFUSAL})))

    def crash(inputs):
        raise TimeoutError("secret detail")
    with pytest.raises(TimeoutError):
        ask((graph, RunnableLambda(crash)))
    assert [(x["status"], x["error"]) for x in lines(usage_file)] == [("refused", None), ("error", "TimeoutError")]
    assert "secret" not in usage_file.read_text()


def test_answer_survives_when_the_log_cannot_be_written(chat, usage_file):  # noqa: F811
    usage_file.parent.write_text("a file where the folder should be")
    assert ask(chat("hello")) == "hello"
