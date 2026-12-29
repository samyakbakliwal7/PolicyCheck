import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "evals/deepeval"))
from common import compare, coverage, reference_product
from retriever import interleave

META = {"source": "policy.pdf", "page": 2}
WORDS = " ".join(map(str, range(30)))


def hit(start, end, **changes):
    return {"text": " ".join(map(str, range(start, end))), "metadata": {**META, **changes}}


def test_same_text_from_another_document_or_page_does_not_count():
    assert coverage(WORDS, META, [hit(0, 30, page=1), hit(0, 30, source="other.pdf")]) == 0


def test_overlapping_chunks_only_count_once():
    assert coverage(WORDS, META, [hit(0, 15), hit(5, 20)]) == 20 / 30
    assert coverage(WORDS, META, [hit(0, 15), hit(15, 30)]) == 1


def test_short_match_threshold():
    assert coverage(WORDS, META, [hit(0, 11)]) == 0
    assert coverage(WORDS, META, [hit(0, 12)]) == 12 / 30


def test_each_insurer_needs_exactly_one_plan():
    refs = [{"insurer": "A", "product": "One"}, {"insurer": "B", "product": "Two"}]
    assert reference_product({"references": refs}, "B") == "Two"
    with pytest.raises(ValueError):
        reference_product({"references": refs + [{"insurer": "A", "product": "Three"}]}, "A")


def test_comparison_passages_take_turns():
    assert interleave([["a1", "a2"], ["b1", "b2"]]) == ["a1", "b1", "a2", "b2"]


def test_compare_counts_changes_per_question():
    result = compare([0, 0.5, 1], [1, 0.5, 0.5])
    assert (result["up"], result["down"], result["change"]) == (1, 1, 0.167)
