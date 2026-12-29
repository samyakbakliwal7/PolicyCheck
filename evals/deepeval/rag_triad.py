"""RAG triad on all 200 questions: contextual relevancy, faithfulness and answer relevancy, by DeepEval.

Writes answers from the passages a finished retriever.py run saved, with the agent's own instructions.
If the model searches again it gets the same passages, unlike in the app. Guardrails are off.

    python evals/deepeval/rag_triad.py --name my_change           # uses the passages of retriever.py --name my_change
    python evals/deepeval/rag_triad.py --compare app my_change
"""
import argparse
import asyncio
from statistics import mean

from common import RUNS, SPLITS, compare, load, make_judge, retry, save
from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from generator import answer_model, write_answer

METRICS = dict(contextual_relevancy=ContextualRelevancyMetric, faithfulness=FaithfulnessMetric,
               answer_relevancy=AnswerRelevancyMetric)


async def run(name):
    out = RUNS / f"triad_{name}"
    out.mkdir(exist_ok=True)
    writer, judge, gate = answer_model(), make_judge(), asyncio.Semaphore(20)

    async def one(i):
        path = out / f"case_{i}.json"
        if path.exists():
            return
        found = load(RUNS / f"retriever_{name}/case_{i}.json")
        question, context = found["input"], found["retrieval_context"]
        async with gate:
            passages = [(p[1:].split(" – ", 1)[0], p) for p in context]
            written = await retry(lambda: write_answer(writer, question, passages))
            test = LLMTestCase(input=question, actual_output=written["answer"], retrieval_context=context)

            async def measure(cls):
                metric = cls(model=judge, include_reason=False)
                await metric.a_measure(test, _show_indicator=False)
                verdicts = getattr(metric, "verdicts_list", None) or getattr(metric, "verdicts", [])
                return dict(score=metric.score, verdicts=[v.model_dump(mode="json") for v in verdicts])

            scores = await asyncio.gather(*(retry(lambda cls=cls: measure(cls)) for cls in METRICS.values()))
        save(path, dict(case=i, input=question, context=context, **written, **dict(zip(METRICS, scores, strict=True))))

    await asyncio.gather(*(one(i) for i in range(1, 201)))


def cases(name):
    return [load(RUNS / f"triad_{name}/case_{i}.json") for i in range(1, 201)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", help="name of the retriever.py run")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.name:
        asyncio.run(run(args.name))
        rows = cases(args.name)
        for split, part in SPLITS.items():
            print(f"{split:12}", {m: round(mean(c[m]["score"] for c in rows[part]), 3) for m in METRICS})
    if args.compare:
        old, new = (cases(name) for name in args.compare)
        for metric in METRICS:
            print(f"{metric:22}{compare([c[metric]['score'] for c in old], [c[metric]['score'] for c in new])}")
