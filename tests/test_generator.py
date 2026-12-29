import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "evals/deepeval"))
from generator import durations, evidence, label


def facts(*states):
    return [dict(status=s) for s in states]


def test_label():
    assert label(facts("stated", "stated"), False) == "correct"
    assert label(facts("stated", "missing"), False) == "incomplete"
    assert label(facts("stated", "missing"), True) == "incomplete"
    assert label(facts("missing"), True) == "not found"
    assert label(facts("missing"), False) == "incomplete"
    assert label(facts("stated", "contradicted"), True) == "wrong"


def test_years_equal_months():
    assert durations("36 months") == durations("a 3-year wait") == {"36"}
    assert durations("Rs. 1,500") == {"1500"}


def test_wrong_evidence_is_same_plan_but_other_topic():
    def row(topic, text, product="P"):
        return dict(context=[text], additional_metadata=dict(category=topic, references=[
            dict(insurer="A", product=product, source="a.pdf", page=1)]))
    words = " ".join(f"w{n}" for n in range(20))
    rows = [row("waiting", words), row("waiting", "same topic"), row("limits", "x " + words),
            row("limits", "other plan", "Q"), row("claims", "how to claim")]
    assert evidence(rows, 0, "right")[0][1].endswith(words)
    assert evidence(rows, 0, "wrong") == [("A", "[A – P | a.pdf, page 1]\nhow to claim")]
