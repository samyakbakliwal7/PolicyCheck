"""Inspect one golden's raw policy search without calling an agent or judge."""

import argparse
import json
from pathlib import Path

from ai_security.store import format_docs, open_store, search_policy_chunks

DATA = Path(__file__).parent / "datasets"


def main():
    rows = json.loads((DATA / "acko_goldens.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=1, choices=range(1, len(rows) + 1))
    case = parser.parse_args().case
    row = rows[case - 1]
    question = row["input"]
    insurer = row["additional_metadata"]["insurer"]
    docs = search_policy_chunks(open_store(), question, insurer)
    if not docs:
        raise SystemExit(f"No policy documents found for {insurer}")
    result = {
        "input": question,
        "insurer": insurer,
        "retrieval_context": [format_docs([doc]) for doc in docs],
        "expected_output": row["expected_output"],
    }
    path = DATA / f"acko_retrieval_{case}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(question)
    for rank, text in enumerate(result["retrieval_context"], 1):
        print(f"\n#{rank} {text}")
    print(f"\nReference answer: {row['expected_output']}\nSaved to {path}")


if __name__ == "__main__":
    main()
