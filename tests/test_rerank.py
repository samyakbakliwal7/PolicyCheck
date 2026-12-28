import pytest

from evals.deepeval.rank_labels import apply_order, average_precision, keep, pool, ranking


def example():
    return dict(case=1, section="1", input="q", retrieval_query="q", expected_output="a",
                retrieval_context=["other", "useful"], precision=0.5, recall=1,
                precision_verdicts=[{"verdict":"no"}, {"verdict":"yes"}], recall_verdicts=[{"verdict":"yes"}])


def test_permutation_reuses_labels_and_preserves_recall():
    result = apply_order(example(), ["useful", "other"])
    assert result["recall"] == result["precision"] == 1
    assert result["precision_verdicts"][0]["verdict"] == "yes"


def test_new_evidence_requires_reassessment():
    assert "recall" not in apply_order(example(), ["useful", "new"])


def test_no_hits_and_multiple_hits():
    assert average_precision([{"verdict":"no"}]) == 0
    assert average_precision([{"verdict":v} for v in ["yes","no","yes"]]) == (1 + 2/3)/2


def test_cohere_ranking_sorts_scores_and_rejects_missing_candidates():
    results = [{"index": i, "relevance_score": s} for i, s in [(2, .9), (0, .5), (1, .1), (3, .5), (4, .2)]]
    assert ranking(results, 5) == ([2, 0, 3, 4], [.5, .1, .9, .5, .2])
    with pytest.raises(ValueError):
        ranking(results[:4], 5)


def test_pool_keeps_baseline_first_and_skips_duplicates():
    assert pool(list("abcd"), list("abefghij")) == list("abcdefgh")


def test_wider_pool_extends_the_smaller_one():
    small = pool(list("abcd"), list("abefghij"))
    assert pool(small, list("jihgfedcbaklm"), 12)[:8] == small


def test_keeping_more_passages_extends_the_shorter_list():
    pool_, scores = list("abcdef"), [.1, .9, .5, .5, .2, .3]
    assert keep(pool_, scores, 4) == ["b", "c", "d", "f"]
    assert keep(pool_, scores, 5) == ["b", "c", "d", "f", "e"]
