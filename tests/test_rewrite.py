from evals.deepeval.baseline import rewrite_query


def test_removes_product_without_dropping_conditions():
    question = "What is the waiting period under my ACKO Health III (Platinum) policy from inception?"
    assert rewrite_query(question) == "What is the waiting period from inception?"


def test_preserves_subject_and_provider_exclusion():
    assert rewrite_query("Is this provider excluded by ACKO Health III?") == (
        "Is this provider excluded by the insurer?"
    )


def test_unrelated_product_unchanged():
    question = "Does another plan cover ACKO Health II?"
    assert rewrite_query(question) == question
