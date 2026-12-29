"""Generate local ACKO drafts from PDF clauses. Existing drafts are reused."""

import argparse
import json
import os
import re
from pathlib import Path

from dotenv import dotenv_values
from pypdf import PdfReader

from ai_security.ingest import DOCS_DIR, load_manifest
from ai_security.paths import PROJECT_ROOT

SOURCE = "acko__acko-health-iii-platinum__wording.pdf"
CLAUSES = [(1, "2.4"), (2, "2.7"), (3, "2.9"), (4, "2.14"), (5, "3.1.1"),
           (6, "3.1.10"), (8, "4.6"), (10, "4.16"), (10, "4.18"), (11, "6.1")]
MODEL = "deepseek/deepseek-v4.1-flash"
DATA = Path(__file__).parent / "datasets"


def passages():
    entry = load_manifest()[SOURCE]
    pdf = PdfReader(DOCS_DIR / SOURCE)
    if entry["uin"] not in pdf.pages[0].extract_text():
        raise ValueError("PDF and manifest UIN differ")
    result = {}
    for page, section in CLAUSES:
        text = pdf.pages[page - 1].extract_text()
        match = re.search(rf"^{re.escape(section)}\. .*?(?=^\d+\.\d+\.)", text, re.M | re.S)
        if not match:
            raise ValueError(f"Check page {page}, section {section}")
        context = " ".join(match.group().split())
        result[context] = dict(source=SOURCE, page=page, section=section,
                               **{k: entry[k] for k in ("insurer", "product", "uin", "doc_type")})
    return result


def generate(contexts):
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
    os.environ["DEEPEVAL_DISABLE_UPDATE_CHECK"] = "1"
    from deepeval.models import OpenRouterModel
    from deepeval.synthesizer import Synthesizer
    from deepeval.synthesizer.config import EvolutionConfig, StylingConfig

    key = os.getenv("OPENROUTER_PILOT_KEY") or dotenv_values(PROJECT_ROOT / ".env").get("OPENROUTER_PILOT_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_PILOT_KEY in .env")
    model = OpenRouterModel(model=MODEL, api_key=key, temperature=0.2,
                            generation_kwargs={"extra_body": {"reasoning": {"enabled": False}}})
    synth = Synthesizer(
        model=model, max_concurrent=3,
        evolution_config=EvolutionConfig(num_evolutions=0),
        styling_config=StylingConfig(
            scenario="An ACKO Health III (Platinum) policyholder asks about their insurance.",
            task="Ask about a specific benefit or rule and its conditions using only this clause.",
            input_format="One natural English question naming ACKO Health III. No section references.",
            expected_output_format="Answer directly in concise English with relevant limits and exceptions. Never infer missing terms.",
        ),
    )
    return synth.generate_goldens_from_contexts(
        contexts=[[text] for text in contexts], max_goldens_per_context=1,
        include_expected_output=True,
    )


def assemble(refs):
    """Validate the reviewed drafts against the current PDF without calling an LLM."""
    from deepeval.dataset import EvaluationDataset, Golden

    goldens = []
    for text, meta in refs.items():
        path = DATA / "drafts" / (meta["section"] + ".json")
        item = Golden.model_validate_json(path.read_text())
        if item.context != [text] or any(item.additional_metadata.get(k) != v for k, v in meta.items()):
            raise ValueError(f"{path} no longer matches the source")
        if not item.input.strip() or not (item.expected_output or "").strip():
            raise ValueError(f"Incomplete draft in {path}")
        goldens.append(item)
    if len({g.input.strip().casefold() for g in goldens}) != len(CLAUSES):
        raise ValueError("Expected one unique question per clause")
    dataset = EvaluationDataset(goldens=goldens)
    rows = [g.model_dump(mode="json", include={"input", "expected_output", "context", "additional_metadata"})
            for g in dataset.goldens]
    output = DATA / "acko_goldens.json"
    output.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} goldens to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--assemble", action="store_true", help="Combine all reviewed drafts offline")
    args = parser.parse_args()
    refs = passages()
    if args.assemble:
        return assemble(refs)
    pending = {}
    for text in list(refs)[:args.limit]:
        meta = refs[text]
        path = DATA / "drafts" / (meta["section"] + ".json")
        print(meta["section"], meta["page"], len(text), "cached" if path.exists() else "pending")
        if not path.exists():
            pending[text] = path
    if args.dry_run or not pending:
        return
    for golden in generate(pending):
        text, = golden.context
        if not golden.input.strip() or not (golden.expected_output or "").strip():
            raise ValueError("Empty question or answer")
        row = dict(input=golden.input, expected_output=golden.expected_output,
                   context=[text], additional_metadata=dict(refs[text], generator=MODEL))
        path = pending.pop(text)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as out:
            json.dump(row, out, indent=2, ensure_ascii=False)
    if pending:
        raise SystemExit("Missing drafts. Run again to retry missing sections.")


if __name__ == "__main__":
    main()
