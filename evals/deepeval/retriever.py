"""Does the app's search find the right policy text? Contextual recall and precision, by DeepEval.

Runs the search the agent uses, on all 200 questions, with the correct plan supplied. No agent and no answer.

    python evals/deepeval/retriever.py --name my_change           # search, judge and report
    python evals/deepeval/retriever.py --compare app my_change    # compare two finished runs

Saved results are reused, so use a new --name after changing the search.
"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from common import (RUNS, SPLITS, compare, load, load_goldens, make_judge, reference_hit, reference_product, retry,
                    save)
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.test_case import LLMTestCase

METRICS = dict(recall=ContextualRecallMetric, precision=ContextualPrecisionMetric)


def interleave(groups):
    """Comparison questions search two insurers: take turns, so neither insurer comes first throughout."""
    return [passage for ranked in zip(*groups, strict=True) for passage in ranked]


def search(goldens, out):
    from ai_security.search import policy_store, search_plan
    policy_store()

    def one(i):
        path = out / f"case_{i + 1}.json"
        if path.exists():
            return
        question, meta = goldens[i]["input"], goldens[i]["additional_metadata"]
        groups = [search_plan(question, f["insurer"], reference_product(meta, f["insurer"])) for f in meta["filters"]]
        save(path, dict(case=i + 1, input=question, expected_output=goldens[i]["expected_output"],
                        retrieval_context=interleave(groups)))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, range(len(goldens))))


async def judge(count, out):
    model, gate = make_judge(), asyncio.Semaphore(20)

    async def one(i):
        path = out / f"case_{i + 1}.json"
        case = load(path)
        test = LLMTestCase(input=case["input"], expected_output=case["expected_output"],
                           retrieval_context=case["retrieval_context"])

        async def measure(name):
            async with gate:
                metric = METRICS[name](model=model, include_reason=False)
                await metric.a_measure(test, _show_indicator=False)
            verdicts = [v.model_dump(mode="json") for v in metric.verdicts]
            if not verdicts or (name == "precision" and len(verdicts) != len(test.retrieval_context)):
                raise ValueError("Invalid verdict count")
            return {name: metric.score, f"{name}_verdicts": verdicts}

        missing = [name for name in METRICS if name not in case]
        for scores in await asyncio.gather(*(retry(lambda name=name: measure(name)) for name in missing)):
            case.update(scores)
        if missing:
            save(path, case)

    await asyncio.gather(*(one(i) for i in range(count)))


def cases(name):
    return [load(RUNS / name / f"case_{i}.json") for i in range(1, 201)]


def report(name, goldens):
    rows = cases(name)
    result = {split: dict(questions=len(rows[part]), **{m: round(mean(c[m] for c in rows[part]), 3) for m in METRICS},
                          reference_found=sum(reference_hit(g, c["retrieval_context"])
                                              for g, c in zip(goldens[part], rows[part], strict=True)))
              for split, part in SPLITS.items()}
    save(RUNS / name / "summary.json", result)
    for split, values in result.items():
        print(f"{split:12}{values}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", help="run name, for example my_change")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.name:
        folder, questions = RUNS / f"retriever_{args.name}", load_goldens()
        folder.mkdir(parents=True, exist_ok=True)
        search(questions, folder)
        asyncio.run(judge(len(questions), folder))
        report(folder.name, questions)
    if args.compare:
        old, new = (cases(f"retriever_{name}") for name in args.compare)
        for metric in METRICS:
            print(f"{metric:12}{compare([c[metric] for c in old], [c[metric] for c in new])}")
