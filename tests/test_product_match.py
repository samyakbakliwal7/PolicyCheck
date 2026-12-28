from collections import Counter

import pytest

from evals.deepeval.report_development import product_matches, product_summary


def test_product_name_and_insurer_must_match_as_pair():
    refs = [{"insurer": "A", "product": "One"}, {"insurer": "B", "product": "Two"}]
    docs = [refs[1], {"insurer": "A", "product": "Two"}, refs[0]]
    assert product_matches(refs, docs) == [True, False, True]


def test_product_match_is_passage_weighted():
    single = Counter([True] * 4)
    comparison = Counter([False] * 8)
    assert product_summary(single + comparison)["product_match_rate"] == 4 / 12
    assert product_summary(comparison)["product_match_rate"] == 0
    with pytest.raises(ValueError):
        product_summary(Counter())


def test_version_is_separate_from_product_identity():
    ref = {"insurer": "A", "product": "One", "uin": "v1"}
    assert product_matches([ref], [dict(ref, uin="v2"), dict(ref, uin=None)]) == [True, True]
