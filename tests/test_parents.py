from evals.deepeval.parents import first_parents, is_heading, make_children, make_parents


def test_headings_are_recognised_but_sentences_are_not():
    assert is_heading("4.2 Waiting Periods") and is_heading("GENERAL EXCLUSIONS") and is_heading("Section B. Claims")
    assert not is_heading("the insured person must notify us") and not is_heading("30 days from discharge.")


def test_a_clause_stays_whole_across_a_page_break():
    rule = "Domiciliary treatment is covered if the patient cannot be moved to a hospital and " * 7
    parents = make_parents([(1, f"2.7 Domiciliary Treatment\n{rule}"), (2, f"it is paid on reimbursement basis only.\n2.8 Next Benefit\n{rule}")])
    assert parents[0][0] == 1 and "2.7" in parents[0][1] and "reimbursement basis only" in parents[0][1]
    assert parents[1] == (2, f"2.8 Next Benefit\n{rule}")


def test_parents_are_bounded_and_keep_every_line():
    lines = [f"line {i} " + "x" * 60 for i in range(100)]
    parents = make_parents([(1, "\n".join(lines))])
    assert all(len(t) <= 1500 for _, t in parents) and all(any(l in t for _, t in parents) for l in lines)
    assert all(len(c) <= 400 for c in make_children(parents[0][1]))


def test_each_parent_counts_once_at_its_best_rank():
    assert first_parents([5, 2, 5, 9, 2, 1], 3) == [5, 2, 9]
