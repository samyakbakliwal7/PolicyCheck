from evals.deepeval.strip_plan import strip_plan


def test_removes_the_plan_phrase_and_keeps_the_question():
    assert strip_plan("Under Niva Bupa Aspire policy, what does 'Renewal' mean?", "Niva Bupa", "Aspire") == "What does 'Renewal' mean?"
    assert strip_plan("Acko Health III (ACKO Platinum) any one illness definition", "Acko",
                      "ACKO Health III (ACKO Platinum)") == "Any one illness definition"


def test_ordinary_words_and_unnamed_plans_are_untouched():
    text = "Does health insurance cover a family member?"
    assert strip_plan(text, "Digit", "Digit Health Insurance Policy") == text


def test_mid_sentence_names_become_this_policy():
    assert strip_plan("Does Niva Bupa Aspire cover eyesight?", "Niva Bupa", "Aspire") == "Does this policy cover eyesight?"
    assert strip_plan("Niva Bupa Aspire mein, points kaise milte hain?", "Niva Bupa", "Aspire") == "Points kaise milte hain?"
