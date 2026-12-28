from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from ai_security import agent_app


@pytest.mark.parametrize("content", ["hello", [{"type": "text", "text": "hello"}]])
def test_agent_returns_plain_text(content):
    with patch.object(agent_app, "ChatGoogleGenerativeAI"), patch.object(
        agent_app, "create_agent"
    ) as create:
        create.return_value.invoke.return_value = {"messages": [AIMessage(content=content)]}
        agent = agent_app.make_agent(None, guard_tools=False)
        assert agent.invoke({"input": "test"}) == "hello"
