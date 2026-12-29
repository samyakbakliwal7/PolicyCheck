"""Faithfulness and answer relevancy of the answer-writing step, scored only by DeepEval.

The model gets the golden context, so the retriever is not involved. Answers are written the same way
as in generator.py. --split test runs the 80 held-out questions. --report combines both splits.

before: the agent's instructions       after: the same plus "answer only what was asked"
"""
import argparse
import asyncio
import os
import random
from statistics import mean

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric

import generator
from baseline import JUDGE, LLMTestCase, OpenRouterModel, save
from depth import ROOT, load

# Development answers were written and judged by generator.py; the held-out ones by this script.
FOLDERS = dict(
    before=dict(development="runs/generator_deepseek_v41/right", test="runs/generator_test_before"),
    after=dict(development="runs/generator_deepseek_v41_only_asked/right", test="runs/generator_test_after"),
)


async def run(prompt):
    from ai_security.llm import chat_model
    from langchain_core.tools import tool

    @tool
    def search_policy_documents(query: str, insurer: str) -> str:
        """Search ONE insurer's health insurance policy documents.
        Use a short, specific query. To compare insurers, call this once per insurer."""

    generator.EXTRA = generator.ONLY_ASKED if prompt == "after" else ""
    goldens = load(ROOT / "test/goldens.json")
    out = ROOT / FOLDERS[prompt]["test"]
    out.mkdir(parents=True, exist_ok=True)
    writer = chat_model().bind_tools([search_policy_documents])
    judge = OpenRouterModel(model=JUDGE, api_key=os.environ["OPENROUTER_PILOT_KEY"], temperature=0,
                            generation_kwargs={"extra_body": {"reasoning": {"enabled": False}}})
    gate = asyncio.Semaphore(8)

    async def retry(action):
        for n in range(4):
            try:
                return await action()
            except Exception:
                if n == 3:
                    raise
                await asyncio.sleep(3 * 2 ** n)

    async def one(i):
        path = out / f"case_{i + 1}.json"
        if path.exists():
            return
        row = goldens[i]
        async with gate:
            passages = generator.evidence(goldens, i, "right")
            written = await retry(lambda: generator.write_answer(writer, row["input"], passages))
            case = dict(case=i + 1, input=row["input"], context=[p for _, p in passages], **written)
            test = LLMTestCase(input=row["input"], actual_output=case["answer"], retrieval_context=case["context"])
            for name, cls, items in (("faithfulness", FaithfulnessMetric, "claims"),
                                     ("relevancy", AnswerRelevancyMetric, "statements")):
                async def measure():
                    metric = cls(model=judge, include_reason=False)
                    await metric.a_measure(test, _show_indicator=False)
                    return dict(score=metric.score, claims=getattr(metric, items),
                                verdicts=[v.model_dump(mode="json") for v in metric.verdicts])
                case[name] = await retry(measure)
            save(path, case)

    await asyncio.gather(*(one(i) for i in range(len(goldens))))
    print(prompt, "done", len(goldens))


def strict(case):
    """DeepEval's own score for penalize_ambiguous_claims=True, from the saved verdicts (no new calls)."""
    from deepeval.metrics.faithfulness.schema import FaithfulnessVerdict
    metric = FaithfulnessMetric(model=OpenRouterModel(model=JUDGE, api_key="unused"), penalize_ambiguous_claims=True)
    metric.verdicts = [FaithfulnessVerdict(**v) for v in case["faithfulness"]["verdicts"]]
    return metric._calculate_score()


def report():
    cases = {p: {s: [load(ROOT / folder / f"case_{i}.json") for i in range(1, n + 1)]
                 for (s, folder), n in zip(FOLDERS[p].items(), (120, 80), strict=True)} for p in FOLDERS}
    scores = dict(faithfulness=lambda c: c["faithfulness"]["score"], faithfulness_strict=strict,
                  answer_relevancy=lambda c: c["relevancy"]["score"])
    result = {}
    for split in ("development", "test", "all"):
        for name, score in scores.items():
            old, new = ([score(c) for c in (cases[p]["development"] + cases[p]["test"] if split == "all"
                                            else cases[p][split])] for p in ("before", "after"))
            change = [b - a for a, b in zip(old, new, strict=True)]
            rng = random.Random(0)
            samples = sorted(mean(rng.choices(change, k=len(change))) for _ in range(5000))
            result[f"{split} {name}"] = dict(before=round(mean(old), 3), after=round(mean(new), 3),
                                            low=round(samples[125], 3), high=round(samples[4874], 3))
    save(ROOT / "runs/generator_scores.json", result)
    for key, value in result.items():
        print(f"{key:34}{value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", choices=list(FOLDERS))
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.prompt:
        asyncio.run(run(args.prompt))
    if args.report:
        report()
