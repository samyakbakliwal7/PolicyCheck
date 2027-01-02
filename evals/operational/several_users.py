"""Does the app stay fast and reliable with several users at once? Runs the full app with every guardrail on (paid).

    python evals/operational/several_users.py --name several_users

The same 20 questions at each level, in one copy of the app. Each user asks the next question as soon as the last one
is answered, which is harder than real use, where people stop to read. About 13 cents.
"""
import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import speed
from ai_security import agent_app, usage_log

LEVELS = [(1, 1), (5, 1), (10, 2)]  # (users at once, times through the questions)
WANTED = {"simple": 8, "comparison": 5, "claim dispute": 4, "hard to answer": 3}


def pick():
    """First questions only, mixed so that one kind does not come all at once."""
    groups = [[chat[0] for kind, chat in speed.CHATS if kind == wanted][:n] for wanted, n in WANTED.items()]
    return [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]


def ask(question):
    started, error = time.perf_counter(), None
    try:
        answer = agent_app.ask(question)
    except Exception as problem:
        answer, error = None, repr(problem)[:300]
    record = usage_log.current()  # set by ask() in this same thread
    return dict(record.counts, question=question, answer=answer, error=error, steps=record.steps,
                status=record.status, seconds=round(time.perf_counter() - started, 2))


def keep_status():
    save = usage_log.Record.save

    def remember(self, status, error=None):
        self.status = status
        save(self, status, error)
    usage_log.Record.save = remember


def main(name):
    out = speed.RUNS / name
    out.mkdir(parents=True)  # fails if the name was used before, so runs are never mixed
    usage_log.LOG_FILE = out / "usage.jsonl"
    speed.watch()
    keep_status()
    agent_app.get_agent(True, False)
    agent_app.build_keyword_indexes(agent_app.POLICY_PRODUCTS)
    questions, levels = pick(), []
    for users, rounds in LEVELS:
        speed.calls.clear()
        began, cpu = time.perf_counter(), time.process_time()
        with ThreadPoolExecutor(users) as pool:
            rows = list(pool.map(ask, questions * rounds))
        took = time.perf_counter() - began
        levels.append(dict(users=users, took=took, cpu=time.process_time() - cpu, rows=rows,
                           cost=sum(c or 0 for _, c in speed.calls)))
        (out / "results.json").write_text(json.dumps(levels, indent=1, ensure_ascii=False))
        waits = [r["seconds"] for r in rows]
        print(f"\n{users} user(s), {len(rows)} questions in {took:.0f} s ({len(rows) / took * 60:.0f} a minute): "
              f"{dict(Counter(r['status'] for r in rows))}\n  wait p50 {speed.percentile(waits, 50):.1f}, "
              f"p95 {speed.percentile(waits, 95):.1f}, slowest {max(waits):.1f} s   "
              f"cost ${levels[-1]['cost']:.4f}   processor busy {levels[-1]['cpu'] / took:.0%} of one core\n  reranker failed "
              f"{sum(r['rerank_failures'] for r in rows)}, router failed {sum(r['router_failures'] for r in rows)}, "
              f"withheld {sum(r['results_withheld'] for r in rows)}")
        for step in dict.fromkeys(s["step"] for r in rows for s in r["steps"]):
            times = [speed.busy(r["steps"], step) for r in rows if any(s["step"] == step for s in r["steps"])]
            print(f"    {step:<20} p50 {speed.percentile(times, 50):>5.1f}   p95 {speed.percentile(times, 95):>5.1f}")
        for r in rows:
            if r["status"] != "answered":
                print("   ", r["status"], r["question"][:70], r["error"] or r["answer"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    main(parser.parse_args().name)
