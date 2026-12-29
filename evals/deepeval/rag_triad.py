"""RAG triad on all 200 questions: contextual relevancy, faithfulness and answer relevancy, by DeepEval.

original: the four chunks per insurer the app retrieves today
improved: plan filter, hybrid search, shortened reranker query (H2)

The passages are the ones saved by the retriever runs, so nothing is searched again. Answers use the
agent's instructions plus "answer only what was asked". If the model searches again it gets the same
passages, unlike the app. Guardrails are off.
"""
import argparse
import asyncio
import os
import random
from statistics import mean

from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric

import generator
from baseline import JUDGE, LLMTestCase, OpenRouterModel, save
from depth import ROOT, load

# Saved retrieval results for questions 1-120 (development) and 1-80 (held-out)
SEARCHES = dict(original=("runs/baseline/case_{}.json", "runs/final_test/b1_{}.json"),
                improved=("runs/h2_stripped/case_{}.json", "runs/h2_test/case_{}.json"))
# Saved by qdrant_compare.py, numbered 1-200. The app's search with a different database or embedding model
DATABASES = {s: f"runs/qdrant/{s}_{{}}.json" for s in ("chroma_small", "qdrant_small", "qdrant_large")}
METRICS = dict(contextual_relevancy=ContextualRelevancyMetric, faithfulness=FaithfulnessMetric,
               answer_relevancy=AnswerRelevancyMetric)


def questions(search):
    """[(golden, retrieved passages)] for all 200, development first."""
    rows = []
    if search in DATABASES:
        goldens = [g for split in ("development", "test") for g in load(ROOT / split / "goldens.json")]
        for i, golden in enumerate(goldens, 1):
            saved = load(ROOT / DATABASES[search].format(i))
            assert saved["input"] == golden["input"]
            rows.append((golden, saved["retrieval_context"]))
        return rows
    for split, path in zip(("development", "test"), SEARCHES[search], strict=True):
        for i, golden in enumerate(load(ROOT / split / "goldens.json"), 1):
            saved = load(ROOT / path.format(i))
            assert saved["input"] == golden["input"]
            rows.append((golden, saved["retrieval_context"]))
    return rows


async def run(search):
    from ai_security.llm import chat_model
    from langchain_core.tools import tool

    @tool
    def search_policy_documents(query: str, insurer: str) -> str:
        """Search ONE insurer's health insurance policy documents.
        Use a short, specific query. To compare insurers, call this once per insurer."""

    generator.EXTRA = generator.ONLY_ASKED
    out = ROOT / f"runs/triad_{search}"
    out.mkdir(exist_ok=True)
    writer = chat_model().bind_tools([search_policy_documents])
    judge = OpenRouterModel(model=JUDGE, api_key=os.environ["OPENROUTER_PILOT_KEY"], temperature=0,
                            generation_kwargs={"extra_body": {"reasoning": {"enabled": False}}})
    gate = asyncio.Semaphore(10)

    async def retry(action):
        for n in range(4):
            try:
                return await action()
            except Exception:
                if n == 3:
                    raise
                await asyncio.sleep(3 * 2 ** n)

    async def one(i, golden, context):
        path = out / f"case_{i}.json"
        if path.exists():
            return
        async with gate:
            passages = [(p[1:].split(" – ", 1)[0], p) for p in context]
            written = await retry(lambda: generator.write_answer(writer, golden["input"], passages))
            case = dict(case=i, input=golden["input"], context=context, **written)
            test = LLMTestCase(input=golden["input"], actual_output=case["answer"], retrieval_context=context)

            async def score(cls):
                async def measure():
                    metric = cls(model=judge, include_reason=False)
                    await metric.a_measure(test, _show_indicator=False)
                    found = getattr(metric, "verdicts_list", None) or getattr(metric, "verdicts", [])
                    return dict(score=metric.score, verdicts=[v.model_dump(mode="json") for v in found])
                return await retry(measure)

            scores = await asyncio.gather(*(score(cls) for cls in METRICS.values()))
            save(path, dict(case, **dict(zip(METRICS, scores, strict=True))))

    await asyncio.gather(*(one(i, g, c) for i, (g, c) in enumerate(questions(search), 1)))
    print(search, "done")


def report(before, after, name):
    pair = (before, after)
    cases = {s: [load(ROOT / f"runs/triad_{s}/case_{i}.json") for i in range(1, 201)] for s in pair}
    result = {}
    for split, part in (("development", slice(0, 120)), ("test", slice(120, 200)), ("all", slice(0, 200))):
        for name in METRICS:
            old, new = ([c[name]["score"] for c in cases[s][part]] for s in pair)
            change = [b - a for a, b in zip(old, new, strict=True)]
            rng = random.Random(0)
            samples = sorted(mean(rng.choices(change, k=len(change))) for _ in range(5000))
            result[f"{split} {name}"] = dict({before: round(mean(old), 3), after: round(mean(new), 3)},
                                            low=round(samples[125], 3), high=round(samples[4874], 3),
                                            up=sum(d > 0 for d in change), down=sum(d < 0 for d in change))
        for s in pair:
            result[f"{split} gave_up {s}"] = sum(c["answer"] == generator.GAVE_UP for c in cases[s][part])
    save(ROOT / f"runs/{name}.json", result)
    for key, value in result.items():
        print(f"{key:34}{value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search", choices=[*SEARCHES, *DATABASES])
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--report-databases", action="store_true")
    args = parser.parse_args()
    if args.search:
        asyncio.run(run(args.search))
    if args.report:
        report("original", "improved", "triad_summary")
    if args.report_databases:
        report("chroma_small", "qdrant_small", "triad_qdrant_small")
        report("chroma_small", "qdrant_large", "triad_qdrant_large")
