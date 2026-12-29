from unittest.mock import Mock, patch

import requests
from langchain_core.documents import Document

from ai_security import agent_app, search
from ai_security.agent_app import choose_plans
from ai_security.store import matching


def doc(text):
    return Document(page_content=text, metadata=dict(insurer="A", product="Gold", source="a.pdf", page=1))


def run(rerank):
    store = Mock()
    store.similarity_search.return_value = [doc(f"meaning {n}") for n in range(4)]
    texts = ["meaning 0", "maternity cover"]
    rows = [(text, doc("").metadata) for text in texts]
    search.keyword_index.cache_clear()
    with patch.object(search, "policy_store", return_value=store), patch.object(search, "rerank", rerank), \
            patch.object(search, "read_all", return_value=rows):
        found = [p.split("]\n")[1] for p in search.search_plan("A Gold maternity", "A", "Gold")]
    search.keyword_index.cache_clear()
    assert store.similarity_search.call_args.kwargs["filter"] == matching(insurer="A", product="Gold")
    return found


def test_keyword_only_passage_can_win_and_four_are_kept():
    assert run(lambda query, pool: list(range(len(pool)))[::-1]) == ["maternity cover", "meaning 3", "meaning 2", "meaning 1"]


def test_search_still_works_when_the_reranker_is_down():
    assert run(Mock(side_effect=requests.ConnectionError)) == [f"meaning {n}" for n in range(4)]


def test_choose_plans(monkeypatch):
    # Set here, because the real list comes from PDFs that are not in the repository
    monkeypatch.setattr(agent_app, "POLICY_PRODUCTS", {"Niva Bupa": {"ReAssure 2.0", "Aspire"}, "HDFC ERGO": {"Optima Secure"}})
    assert choose_plans("Niva Bupa", "Aspire") == (["Aspire"], "")
    assert choose_plans("Niva Bupa", "not_named") == (["Aspire", "ReAssure 2.0"], "")
    for insurer, plan in (("Star Health", "not_named"), ("Niva Bupa", "not_in_list"), ("Niva Bupa", "Optima Secure")):
        plans, message = choose_plans(insurer, plan)
        assert plans == [] and message.startswith("NO DOCUMENTS")
