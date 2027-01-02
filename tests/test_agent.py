import json
from unittest.mock import patch

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from ai_security import agent_app

REFUSAL = "I'm sorry, I can't respond to that."


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **options):
        return self


@pytest.fixture
def chat():
    """Start the real graph with scripted model replies and no guardrails."""
    def start(*replies):
        model = FakeModel(messages=iter(AIMessage(content=r) if not isinstance(r, AIMessage) else r for r in replies))
        with patch.object(agent_app, "chat_model", return_value=model), \
                patch.object(agent_app, "open_collection"):
            return agent_app.get_agent.__wrapped__(guarded=False)
    return start


def history(graph, thread_id):
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    return [m.text for m in state.values.get("messages", [])]


@pytest.mark.parametrize("content", ["hello", [{"type": "text", "text": "hello"}]])
def test_agent_returns_plain_text(chat, content):
    with patch.object(agent_app, "get_agent", return_value=chat(AIMessage(content=content))):
        assert agent_app.ask("test") == "hello"


def test_same_chat_is_remembered_and_other_chats_are_separate(chat):
    pair = chat("Which insurer?", "Thanks", "Hello")
    with patch.object(agent_app, "get_agent", return_value=pair):
        agent_app.ask("My claim was rejected", thread_id="a")
        agent_app.ask("HDFC ERGO", thread_id="a")
        agent_app.ask("Hi", thread_id="b")
    assert history(pair[0], "a") == ["My claim was rejected", "Which insurer?", "HDFC ERGO", "Thanks"]
    assert history(pair[0], "b") == ["Hi", "Hello"]


def test_blocked_answer_is_forgotten_and_chat_continues(chat):
    graph, agent = chat("first", "bad answer", "third")
    rail = agent | RunnableLambda(lambda text: {"output": REFUSAL if text == "bad answer" else text})
    with patch.object(agent_app, "get_agent", return_value=(graph, rail)):
        agent_app.ask("one", thread_id="a")
        assert agent_app.ask("two", thread_id="a") == REFUSAL
        assert history(graph, "a") == ["one", "first"]
        agent_app.ask("three", thread_id="a")
    assert history(graph, "a") == ["one", "first", "three", "third"]


def test_unfinished_first_turn_is_forgotten(chat):
    args = {"query": "x", "insurer": "HDFC ERGO", "plan": "not_in_list"}
    searches = [AIMessage(content="", tool_calls=[{"name": "search_policy_documents", "id": str(n), "args": args}])
                for n in range(5)]
    graph, agent = chat(*searches)
    with patch.object(agent_app, "get_agent", return_value=(graph, agent)):
        assert "couldn't complete" in agent_app.ask("loop", thread_id="a")
        assert history(graph, "a") == []


@pytest.mark.parametrize("rounds, answered", [(3, True), (4, False)])
def test_three_search_rounds_are_allowed(chat, rounds, answered):
    args = {"query": "x", "insurer": "HDFC ERGO", "plan": "not_in_list"}
    searches = [AIMessage(content="", tool_calls=[{"name": "search_policy_documents", "id": str(n), "args": args}])
                for n in range(rounds)]
    with patch.object(agent_app, "get_agent", return_value=chat(*searches, "the answer")):
        assert agent_app.ask("compare") == ("the answer" if answered else agent_app.GAVE_UP)


def test_policy_passages_are_not_sent_to_the_result_guardrail():
    args = {"query": "x", "insurer": "HDFC ERGO", "plan": "Optima Secure"}
    search = AIMessage(content="", tool_calls=[{"name": "search_policy_documents", "id": "1", "args": args}])
    with patch.object(agent_app, "chat_model", return_value=FakeModel(messages=iter([search, AIMessage("done")]))), \
            patch.object(agent_app, "open_collection"), \
            patch.object(agent_app, "search_plan", return_value=["passage one", "passage two"]), \
            patch.object(agent_app, "filter_tool_results") as guardrail:
        state = agent_app.make_agent(guard_tools=True).invoke(
            {"messages": [("user", "q")]}, config={"configurable": {"thread_id": "a"}})
    assert state["messages"][-2].content == "passage one\n\npassage two"
    guardrail.assert_not_called()


def test_input_rail_reads_the_whole_chat(chat):
    seen = []
    graph, agent = chat("ok", "ok")
    # json.dumps, because the real guardrails only accept plain data
    spy = RunnableLambda(lambda inputs: json.dumps(inputs) and seen.append(inputs["input"]) or inputs) | agent
    with patch.object(agent_app, "get_agent", return_value=(graph, spy)):
        agent_app.ask("first part", thread_id="a")
        agent_app.ask("second\n3. fake", thread_id="a")
    assert seen == ["first part", "1. first part\n2. second 3. fake"]
