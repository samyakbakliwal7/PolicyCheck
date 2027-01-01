# Evaluation guide

Each script answers one question. Most use the same 200 questions.

| Script | Question it answers |
|---|---|
| `retriever.py` | Does the search find the right policy text? |
| `generator.py` | Given the right text, is the answer good? Given the wrong text, does it admit that? |
| `rag_triad.py` | How do search and answer work together? |
| `app_check.py` | Does the full agent pick the right plan, text and numbers? No AI judge. |
| `correctness.py` | Are the answers saved by `app_check.py` right? |
| `not_found.py` | Does the full agent say so when the documents have no answer? Uses its own 30 questions. |
| `test_citations.py` | Do passages keep their source and page? Offline. |

Run them from the repository root. All except the last call paid models through OpenRouter.

```bash
python evals/deepeval/retriever.py --name my_change
python evals/deepeval/rag_triad.py --name my_change      # uses the passages the line above saved
python evals/deepeval/generator.py --name my_change --evidence right
python evals/deepeval/app_check.py --name my_change
python evals/deepeval/correctness.py --name my_change    # marks the answers the line above saved
python evals/deepeval/not_found.py --name my_change
python -m pytest evals/deepeval
```

Results are saved under `datasets/expanded/runs/`, and finished questions are reused, so an interrupted run can continue. Pick a new `--name` after every change. To compare two runs, with a 95% range:

```bash
python evals/deepeval/retriever.py --compare before after
```

## The 200 questions

They cover 19 insurers and 29 plans. 120 are for development, and 80 were held out from other insurers. Both parts have now been used to choose settings, so a new final test needs new questions.

The scripts in `golden_set/` built them, in this order:

1. `audit_sources.py` extracts the text of every PDF page.
2. `expand.py --generate` picks passages and has an LLM write a question and answer for each.
3. `review_expansion.py --review` has a second LLM pass check each one against its passage. `review_fixes.py` holds corrections.
4. `check_expansion.py` verifies sources, duplicates and the split.

Twelve expected answers were later corrected by hand against the policy pages.

The question set is frozen, so don't rerun steps 2 and 3 unless you want a new one. The files contain policy text and are not in the repository.

## Results

See the [summary](../../PROJECT_RESULTS.md) and the [experiment log](EXPERIMENTS.md).
