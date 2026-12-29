"""Run the real agent on all 200 questions. No plan is supplied, so it must recognise it from the question.

Checks need no judge: plan chosen, reference text retrieved, expected numbers in the answer.
Guardrails are off. Reruns reuse saved answers in runs/NAME.
"""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from baseline import save
from depth import ROOT, load
from generator import durations
from report_rerank import reference_hit

NOT_FOUND = r"could ?n[o'’]?t find|(?:not|n't|n’t) (?:find|found)|do(?:es)? not (?:state|specify|mention|contain|include)|don[’']t have|nahi mil"


def main(name):
    from ai_security import agent_app
    out = ROOT / "runs" / name
    out.mkdir(exist_ok=True)
    goldens = load(ROOT / "development/goldens.json") + load(ROOT / "test/goldens.json")
    # make_agent returns only the final text, so keep the graph it builds to read the searches too.
    graphs, create = [], agent_app.create_agent

    def keep(**options):
        graphs.append(create(**options))
        return graphs[0]

    with patch.object(agent_app, "create_agent", keep):
        agent_app.make_agent(guard_tools=False)
    graph = graphs[0]

    def ask(i):
        path = out / f"case_{i + 1}.json"
        if path.exists():
            return
        for attempt in range(3):
            try:
                messages = graph.invoke({"messages": [{"role": "user", "content": goldens[i]["input"]}]},
                                        config={"recursion_limit": agent_app.MAX_STEPS})["messages"]
                break
            except agent_app.GraphRecursionError:
                messages = []
                break
            except Exception:
                if attempt == 2:
                    raise
        calls = [c for m in messages for c in getattr(m, "tool_calls", [])]
        texts = [m.text for m in messages if m.type == "tool" and m.name == "search_policy_documents"]
        passages = [p for t in texts for p in re.split(r"\n\n(?=\[[^\n]+ – [^\n]+ \| [^\n]+, page \d+\]\n)", t) if p.startswith("[")]
        save(path, dict(case=i + 1, input=goldens[i]["input"], calls=[dict(tool=c["name"], **c["args"]) for c in calls],
                        passages=passages, answer=messages[-1].text if messages else ""))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(ask, range(len(goldens))))

    cases = [load(out / f"case_{i}.json") for i in range(1, len(goldens) + 1)]
    result = dict(plan_right=0, plan_covered_not_named=[], plan_missed=[], extra_plan=[], gave_up=[], says_not_found=[],
                  references_hit=0, numbers_present=0, numbers_total=0)
    for g, c in zip(goldens, cases, strict=True):
        wanted = {(r["insurer"], r["product"]) for r in g["additional_metadata"]["references"]}
        searched = {(x.get("insurer"), x.get("plan")) for x in c["calls"] if x["tool"] == "search_policy_documents"}
        if wanted <= searched:
            result["plan_right"] += 1
        elif all(w in searched or (w[0], "not_named") in searched for w in wanted):
            result["plan_covered_not_named"].append(c["case"])
        else:
            result["plan_missed"].append(c["case"])
        if any(s not in wanted and s[1] != "not_named" for s in searched):
            result["extra_plan"].append(c["case"])
        if not c["answer"]:
            result["gave_up"].append(c["case"])
        elif re.search(NOT_FOUND, c["answer"][:300], re.I):
            result["says_not_found"].append(c["case"])
        result["references_hit"] += reference_hit(g, c["passages"])
        numbers = durations(g["expected_output"])
        result["numbers_total"] += bool(numbers)
        result["numbers_present"] += bool(numbers) and numbers <= durations(c["answer"])
    save(out / "summary.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="app_check")
    main(parser.parse_args().name)
