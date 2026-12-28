from evals.deepeval.bm25 import BM25


def test_rare_exact_term_wins_and_unmatched_texts_are_left_out():
    index = BM25(["policy cover for room rent", "policy cover for balloon sinuplasty", "grace period"])
    assert index.top("Balloon Sinuplasty policy", 3) == [1, 0]
    assert index.top("Balloon Sinuplasty policy", 1) == [1]
    assert index.top("unknown", 3) == []
