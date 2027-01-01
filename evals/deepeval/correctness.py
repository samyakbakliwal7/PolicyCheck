"""Is the app's final answer right? Correctness, by DeepEval's GEval.

Compares the answers saved by app_check.py with the expected answers. Nothing is searched or written again.
An answer passes if its main answer is right, even if one condition is missing.

    python evals/deepeval/correctness.py --name my_change         # the --name used with app_check.py

Saved scores are reused. Delete runs/correctness_NAME after changing the rules below.
"""
import argparse
import asyncio
from statistics import mean

from common import RUNS, SPLITS, load, load_goldens, make_judge, retry, save
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams

STEPS = [
    "From the expected output, identify the main answer: the facts that directly answer the input, such as the yes/no "
    "conclusion, the number, the limit or the period. Treat anything else in it as a supporting condition.",
    "Check whether the actual output gives the same main answer. Different wording, another language and equal units "
    "are the same, for example 3 years and 36 months, or 1 lakh and 100,000.",
    "Check whether the actual output contradicts the expected output: a statement that cannot be true at the same time, "
    "such as a different number or the opposite conclusion. A contradiction is a serious error.",
    "Check whether the actual output says it could not find the main answer. That counts as a missing main answer.",
    "A missing supporting condition is only a small error. Do not penalise length, extra detail, citations or caveats "
    "unless they contradict the expected output.",
]
RUBRIC = [
    Rubric(score_range=(0, 2), expected_outcome="The main answer is wrong or contradicts the expected output."),
    Rubric(score_range=(3, 5), expected_outcome="The main answer is missing, or only part of it is given."),
    Rubric(score_range=(6, 8), expected_outcome="The main answer is right, but a supporting condition is missing."),
    Rubric(score_range=(9, 10), expected_outcome="The main answer and the supporting conditions are right."),
]
PASS = 0.6


async def mark(judge, question, expected, answer):
    metric = GEval(name="Correctness", evaluation_steps=STEPS, rubric=RUBRIC, threshold=PASS, model=judge,
                   evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
                                      SingleTurnParams.EXPECTED_OUTPUT])
    await metric.a_measure(LLMTestCase(input=question, actual_output=answer, expected_output=expected),
                           _show_indicator=False)
    return dict(score=metric.score, passed=metric.score >= PASS, reason=metric.reason)


async def run(name):
    goldens, out = load_goldens(), RUNS / f"correctness_{name}"
    out.mkdir(exist_ok=True)
    judge, gate = make_judge(), asyncio.Semaphore(20)

    async def one(i, golden):
        path = out / f"case_{i}.json"
        if path.exists():
            return load(path)
        answer = load(RUNS / name / f"case_{i}.json")
        assert answer["input"] == golden["input"]
        async with gate:
            result = await retry(lambda: mark(judge, golden["input"], golden["expected_output"],
                                              answer["answer"] or "No answer."))
        case = dict(case=i, input=golden["input"], expected_output=golden["expected_output"],
                    answer=answer["answer"], **result)
        save(path, case)
        return case

    cases = await asyncio.gather(*(one(i, g) for i, g in enumerate(goldens, 1)))
    summary = {split: dict(questions=len(cases[part]), passed=sum(c["passed"] for c in cases[part]),
                           average=round(mean(c["score"] for c in cases[part]), 3)) for split, part in SPLITS.items()}
    summary["failed"] = [c["case"] for c in cases if not c["passed"]]
    save(out / "summary.json", summary)
    for key, value in summary.items():
        print(f"{key:12}{value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="name of the app_check.py run")
    asyncio.run(run(parser.parse_args().name))
