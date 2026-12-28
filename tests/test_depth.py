from evals.deepeval.depth import coverage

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
