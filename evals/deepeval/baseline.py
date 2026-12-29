"""Score raw retrieval on the selected dataset. Each named run keeps its own snapshots."""

import argparse
import asyncio
import json
import os
import re
from importlib.metadata import version
from pathlib import Path
from statistics import mean

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
os.environ["DEEPEVAL_DISABLE_UPDATE_CHECK"] = "1"

from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.models import OpenRouterModel
from deepeval.test_case import LLMTestCase

from ai_security.store import CHUNKS_PER_SEARCH, COLLECTION, embeddings, format_docs, open_store, search_policy_chunks

DATA = Path(__file__).parent / "datasets"
JUDGE = "deepseek/deepseek-v4.1-flash"


def rewrite_query(question):
    """Q1 pilot only. All indexed ACKO documents belong to one product."""
    product = r"ACKO Health III\b(?: (?:Platinum|\(Platinum\)))?(?: policy)?"
    text = re.sub(r"^For my " + product + r",\s*", "", question, flags=re.I)
    text = re.sub(r" under (?:my )?" + product, "", text, flags=re.I)
    text = re.sub(product, "the insurer", text, flags=re.I)
    return text[:1].upper() + text[1:]


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def reference_product(meta, insurer):
    products = {r["product"] for r in meta["references"] if r["insurer"] == insurer}
    if len(products) != 1 or not all(products):
        raise ValueError(f"Expected one known product for {insurer}")
    return products.pop()


def retrieve(store, query, meta, doc_type=None, product_filter=False):
    from itertools import zip_longest
    filters = meta.get("filters") or [{"insurer": meta["insurer"]}]
    groups = []
    for f in filters:
        insurer = f["insurer"]
        product = reference_product(meta, insurer) if product_filter else None
        groups.append(search_policy_chunks(store, query, insurer, doc_type=doc_type, product=product))
    return [d for pair in zip_longest(*groups) for d in pair if d is not None]


async def run(folder, rows, limit, doc_type, rewrite, product_filter=False):
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(embedding=embeddings().model, collection=COLLECTION, k=CHUNKS_PER_SEARCH,
                  judge=JUDGE, temperature=0, deepeval=version("deepeval"),
                  query="verbatim", filter="golden insurer")
    queries = [rewrite_query(r["input"]) if rewrite else r["input"] for r in rows]
    if rewrite:
        config["query"] = "remove ACKO product name v1"
    if any("filters" in r["additional_metadata"] for r in rows):
        config["filter"] = "known insurer(s), top k per insurer, round robin"
    reuse = False
    if product_filter:
        baseline = folder.parent / "baseline"
        original = json.loads((baseline / "snapshot.json").read_text())
        reuse = original == {"config": config, "goldens": rows} and not doc_type
        config["filter"] += " + known product per insurer"
    if doc_type:
        config["filter"] += f" + doc_type={doc_type}"
    snapshot = folder / "snapshot.json"
    inputs = dict(config=config, goldens=rows)
    if rewrite:
        inputs["queries"] = queries
    if snapshot.exists() and json.loads(snapshot.read_text()) != inputs:
        raise SystemExit("Configuration or goldens changed. Choose a new --run name.")
    save(snapshot, inputs)
    store = open_store()
    judge = OpenRouterModel(model=JUDGE, api_key=os.environ["OPENROUTER_PILOT_KEY"], temperature=0,
                            generation_kwargs={"extra_body": {"reasoning": {"enabled": False}}})
    semaphore = asyncio.Semaphore(6)

    async def score(index, row):
        async with semaphore:
            path = folder / f"case_{index}.json"
            if path.exists():
                result = json.loads(path.read_text())
            else:
                docs = await asyncio.to_thread(retrieve, store, queries[index - 1], row["additional_metadata"], doc_type, product_filter)
                if not docs:
                    raise ValueError(f"Empty search for case {index}. Check the index.")
                result = dict(case=index, retrieval_query=queries[index - 1], section=row["additional_metadata"].get("section") or row["additional_metadata"]["id"],
                              input=row["input"], expected_output=row["expected_output"],
                              retrieval_context=[format_docs([doc]) for doc in docs])
                if reuse:
                    prior = json.loads((baseline / path.name).read_text())
                    if all(prior.get(k) == v for k, v in result.items()):
                        for label in ("precision", "recall"):
                            result[label] = prior[label]
                            result[label + "_verdicts"] = prior[label + "_verdicts"]
                        result["verdict_source"] = "identical baseline inputs"
                save(path, result)
            test = LLMTestCase(input=result["input"], expected_output=result["expected_output"],
                               retrieval_context=result["retrieval_context"])
            for label, metric_type in [("recall", ContextualRecallMetric), ("precision", ContextualPrecisionMetric)]:
                if label in result:
                    continue
                metric = metric_type(model=judge, include_reason=False)
                await metric.a_measure(test)
                verdicts = [v.model_dump(mode="json") for v in metric.verdicts]
                if not verdicts or (label == "precision" and len(verdicts) != len(test.retrieval_context)):
                    raise ValueError(f"Invalid verdict count for {label}, case {index}")
                result[label] = metric.score
                result[label + "_verdicts"] = verdicts
                save(path, result)
            print(index, result["recall"], result["precision"], flush=True)
            return {k: result[k] for k in ("case", "section", "recall", "precision")}

    async def retry(index, row):
        for attempt in range(3):
            try:
                return await score(index, row)
            except Exception as error:
                if attempt == 2:
                    raise
                print(f"Retrying case {index} after {type(error).__name__}", flush=True)
                await asyncio.sleep(2 ** attempt)

    scores = await asyncio.gather(*(retry(i, row) for i, row in enumerate(rows[:limit], 1)))
    averages = {key: mean(s[key] for s in scores) for key in ("recall", "precision")}
    summary = "summary.json" if limit == len(rows) else f"summary_first_{limit}.json"
    save(folder / summary, dict(config=config, averages=averages, cases=scores))
    print(averages)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="baseline")
    parser.add_argument("--dataset", choices=["pilot", "starter-dev", "development"], default="pilot")
    parser.add_argument("--dry-run", action="store_true", help="Validate cases without API calls")
    parser.add_argument("--doc-type", choices=["wording"], help="Restrict search to policy wording")
    parser.add_argument("--rewrite", action="store_true", help="Remove ACKO product wording from search only")
    parser.add_argument("--product-filter", action="store_true", help="Use known reference product per insurer")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.product_filter and args.dataset != "development":
        parser.error("Use --dataset development for product filtering")
    source = DATA / "acko_goldens.json"
    runs = DATA
    if args.dataset != "pilot":
        if args.rewrite:
            parser.error("The ACKO rewrite is pilot-only")
        root = DATA / ("expanded/starter" if args.dataset == "starter-dev" else "expanded")
        source = root / "development/goldens.json"
        runs = root / "runs"
    rows = json.loads(source.read_text())
    if args.limit is None:
        args.limit = len(rows)
    if not 1 <= args.limit <= len(rows):
        parser.error("Limit must be between 1 and the dataset size")
    if args.dry_run:
        from deepeval.dataset import Golden
        for row in rows[:args.limit]:
            item = Golden.model_validate(row)
            meta = item.additional_metadata
            if not (meta.get("insurer") or meta.get("filters")) or not item.expected_output or not item.context:
                parser.error("Incomplete golden")
        print(f"Validated {args.limit} cases from {source}")
        parser.exit()
    if not args.run.replace("-", "").replace("_", "").isalnum():
        parser.error("Use letters, digits, underscores or hyphens in the run name")
    if (args.doc_type or args.rewrite or args.product_filter) and args.run == "baseline":
        parser.error("Choose a separate --run for retrieval experiments")
    asyncio.run(run(runs / args.run, rows, args.limit, args.doc_type, args.rewrite, args.product_filter))
