from unittest.mock import Mock

from ai_security.store import search_policy_chunks


def test_baseline_uses_only_insurer():
    store = Mock()
    search_policy_chunks(store, "query", "Acko")
    store.similarity_search.assert_called_once_with("query", k=4, filter={"insurer": "Acko"})


def test_wording_experiment_keeps_insurer_and_k():
    store = Mock()
    search_policy_chunks(store, "query", "Acko", doc_type="wording")
    store.similarity_search.assert_called_once_with(
        "query", k=4, filter={"$and": [{"insurer": "Acko"}, {"doc_type": "wording"}]}
    )


def test_comparison_queries_each_insurer_and_interleaves_results():
    from evals.deepeval.baseline import retrieve

    store = Mock()
    store.similarity_search.side_effect = [["a1", "a2"], ["b1"]]
    filters = [{"insurer": "A"}, {"insurer": "B"}]
    assert retrieve(store, "query", {"filters": filters}) == ["a1", "b1", "a2"]
    assert [c.kwargs["filter"] for c in store.similarity_search.call_args_list] == filters


def test_product_filter_pairs_each_insurer_with_its_own_product():
    from evals.deepeval.baseline import retrieve

    store = Mock()
    store.similarity_search.side_effect = [["a"], ["b"]]
    meta = {"filters": [{"insurer": "A"}, {"insurer": "B"}],
            "references": [{"insurer": "B", "product": "Two"},
                           {"insurer": "A", "product": "One"}]}
    assert retrieve(store, "query", meta, product_filter=True) == ["a", "b"]
    assert [c.kwargs for c in store.similarity_search.call_args_list] == [
        {"k": 4, "filter": {"$and": [{"insurer": "A"}, {"product": "One"}]}},
        {"k": 4, "filter": {"$and": [{"insurer": "B"}, {"product": "Two"}]}},
    ]


def test_product_filter_rejects_ambiguous_products():
    import pytest
    from evals.deepeval.baseline import reference_product

    refs = [{"insurer": "A", "product": p} for p in ["One", "Two"]]
    with pytest.raises(ValueError):
        reference_product({"references": refs}, "A")
