"""Shared by the evaluation scripts: the 200 questions, the judge, saved results and comparisons."""
import asyncio
import json
import os
import random
import re
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
os.environ["DEEPEVAL_DISABLE_UPDATE_CHECK"] = "1"

from deepeval.models import OpenRouterModel

from ai_security.llm import KEY_NAME, MODEL as JUDGE

ROOT = Path(__file__).resolve().parent / "datasets" / "expanded"
RUNS = ROOT / "runs"
SPLITS = dict(development=slice(0, 120), test=slice(120, 200), all=slice(0, 200))


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_goldens():
    """All 200 questions: 1-120 development, 121-200 held-out test."""
    return load(ROOT / "development/goldens.json") + load(ROOT / "test/goldens.json")


def make_judge():
    return OpenRouterModel(model=JUDGE, api_key=os.environ[KEY_NAME], temperature=0,
                           generation_kwargs={"extra_body": {"reasoning": {"enabled": False}}})


async def retry(action, tries=4):
    for n in range(tries):
        try:
            return await action()
        except Exception:
            if n == tries - 1:
                raise
            await asyncio.sleep(3 * 2 ** n)


def reference_product(meta, insurer):
    """The one plan of this insurer that the question is about."""
    products = {r["product"] for r in meta["references"] if r["insurer"] == insurer}
    if len(products) != 1 or not all(products):
        raise ValueError(f"Expected one known product for {insurer}")
    return products.pop()


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def coverage(reference, meta, hits):
    """Fraction of the reference text found on its own page, in exact runs of at least 12 words."""
    words = tokens(reference)
    if not words:
        raise ValueError("Empty reference")
    covered = set()
    for hit in hits:
        if any(hit["metadata"][k] != meta[k] for k in ("source", "page")):
            continue
        matcher = SequenceMatcher(None, words, tokens(hit["text"]), autojunk=False)
        for start, _, length in matcher.get_matching_blocks():
            if length >= min(12, len(words)):
                covered.update(range(start, start + length))
    return len(covered) / len(words)


def reference_hit(golden, passages):
    """Judge-free check: do the passages overlap every reference on its cited page?"""
    hits = []
    for p in passages:
        header, text = p.split("]\n", 1)
        source, page = header.split(" | ", 1)[1].rsplit(", page ", 1)
        hits.append(dict(text=text, metadata=dict(source=source, page=int(page))))
    references = golden["additional_metadata"]["references"]
    return all(coverage(text, ref, hits) > 0 for text, ref in zip(golden["context"], references, strict=True))


def compare(before, after):
    """Mean change per question, with a 95% range from 5,000 resamples."""
    change = [b - a for a, b in zip(before, after, strict=True)]
    rng = random.Random(0)
    means = sorted(mean(rng.choices(change, k=len(change))) for _ in range(5000))
    return dict(before=round(mean(before), 3), after=round(mean(after), 3), change=round(mean(change), 3),
                low=round(means[125], 3), high=round(means[4874], 3),
                up=sum(c > 0 for c in change), down=sum(c < 0 for c in change))
