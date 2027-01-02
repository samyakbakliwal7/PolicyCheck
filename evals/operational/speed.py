"""How long does a question take, and what does it cost? Runs the full app with every guardrail on (paid).

    python evals/operational/speed.py --name one_at_a_time              # ask the 40 questions, then summarise
    python evals/operational/speed.py --name one_at_a_time --summary    # summarise a saved run again (free)

The app logs its own times. This script also reads the exact cost of every OpenRouter reply, and streams the
main model's words so that it can time the first one. The app itself shows an answer only when it is complete.
Questions run one at a time. Set ROUTE_LONG_ANSWERS=0 to measure without the router.
"""
import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import aiohttp
import httpx
import requests
from langchain_openai import ChatOpenAI

from ai_security import agent_app, llm, usage_log

RUNS = Path(__file__).parent / "runs"
# (kind, one chat). Later questions in a chat are follow-ups.
CHATS = [
    ("simple", ["What is the waiting period for pre-existing diseases in HDFC ERGO Optima Secure?",
                "And for cataract surgery?"]),
    ("comparison", ["Which has a shorter waiting period for diabetes, Niva Bupa Aspire or Care Supreme?"]),
    ("claim dispute", ["Care Health rejected my claim on Care Supreme for not disclosing high blood pressure. "
                       "What can I do?"]),
    ("hard to answer", ["Does ManipalCigna ProHealth Prime (Active Plan) cover air ambulance?"]),
    ("simple", ["Is there a room rent limit in Niva Bupa ReAssure 2.0?",
                "What about ICU charges?"]),
    ("simple", ["Does Acko Platinum cover maternity?"]),
    ("simple", ["What is the grace period for paying the renewal premium in Aditya Birla Activ One?",
                "What happens if I still don't pay after that?"]),
    ("comparison", ["Compare the restore benefit in Optima Secure and ReAssure 2.0."]),
    ("claim dispute", ["Star Health refused my knee replacement claim as a pre-existing disease. "
                       "How have such cases gone?"]),
    ("simple", ["How many days before hospitalisation are covered in SBI General Health Alpha?"]),
    ("simple", ["Is AYUSH treatment covered in Tata AIG MediCare Select?",
                "Does the hospital need any special registration for it?"]),
    ("comparison", ["Compare co-payment in Care Supreme and ICICI Lombard Complete Health Insurance."]),
    ("simple", ["What is the initial waiting period in Digit Health Care Plus?"]),
    ("simple", ["Are organ donor expenses covered under the New India Mediclaim Policy?",
                "Is there any limit on that?"]),
    ("claim dispute", ["Niva Bupa says my hospital stay was not medically necessary and rejected my Aspire claim. "
                       "What are my options?", "How long do I have to complain?"]),
    ("hard to answer", ["What is the claim settlement ratio of Care Health?"]),
    ("simple", ["What are the cataract limits in the National Mediclaim Policy?"]),
    ("comparison", ["Which is better for my 65 year old parents, Care Supreme or Niva Bupa Aspire?"]),
    ("simple", ["Does the Oriental Happy Family Floater cover day care procedures?"]),
    ("simple", ["How do I port my policy to Bajaj Allianz My Health Care Plan?",
                "Will I keep my waiting period credit?"]),
    ("claim dispute", ["My claim was denied because I informed the insurer late. "
                       "I have HDFC ERGO Optima Secure. Is that allowed?"]),
    ("comparison", ["Compare bariatric surgery cover in Aditya Birla Activ One and Tata AIG MediCare Select."]),
    ("simple", ["optima secure me dental treatment cover hota hai kya?"]),
    ("hard to answer", ["What is the waiting period for hernia in Star Health Comprehensive?"]),
    ("claim dispute", ["New India paid only part of my hospital bill because of room rent. "
                       "I have the New India Floater Mediclaim. Can I fight this?"]),
    ("simple", ["Is home treatment covered in Chola Flexi Health Supreme?"]),
    ("comparison", ["Compare ambulance cover in the two United India plans."]),
    ("simple", ["What is the cumulative bonus in IFFCO Tokio Health Protector Assure?"]),
    ("simple", ["Can I cancel my Reliance HealthGain policy and get a refund?", "How much would I get after 4 months?"]),
    ("claim dispute", ["My cancer claim was rejected because the insurer says I hid my smoking. "
                       "Have people won cases like this?"]),
    ("comparison", ["Compare the waiting periods of Acko Platinum, ICICI Complete Health Insurance "
                    "and Aditya Birla Activ One."]),
    ("hard to answer", ["What does Future Generali cover for mental illness?"]),
]
calls = []  # (kind, cost) for every OpenRouter reply
hosts = []  # which company served each piece of the main model's replies
first_words = []  # one per main model call: seconds from the question, and from the start of that call


def note(url, body):
    """Remember what one OpenRouter reply cost."""
    if "openrouter.ai" not in str(url):
        return
    usage = json.loads(body).get("usage") or {}
    kind = "rerank" if "/rerank" in str(url) else "router" if "/decisions" in str(url) else "embedding" if "/embeddings" in str(url) else "chat"
    calls.append((kind, usage.get("cost")))


def watch():
    """Read every reply as it arrives. The libraries behind the app use three different HTTP clients."""
    clients = [httpx]
    try:
        import httpx2
        clients.append(httpx2)
    except ImportError:
        pass
    for lib in clients:
        sync_send, async_send = lib.Client.send, lib.AsyncClient.send

        def send(self, request, _send=sync_send, **options):
            reply = _send(self, request, **options)
            if not options.get("stream"):
                note(request.url, reply.content)
            return reply

        async def asend(self, request, _send=async_send, **options):
            reply = await _send(self, request, **options)
            if not options.get("stream"):
                note(request.url, reply.content)
            return reply
        lib.Client.send, lib.AsyncClient.send = send, asend

    plain_send, read = requests.Session.send, aiohttp.ClientResponse.read

    def rsend(self, request, **options):
        reply = plain_send(self, request, **options)
        note(request.url, reply.content)
        return reply

    async def aread(self):
        new = self._body is None
        body = await read(self)
        if new:
            note(self.url, body)
        return body
    requests.Session.send, aiohttp.ClientResponse.read = rsend, aread


def stream_main_model():
    """Stream the main model, noting when each reply's first word arrives and what the reply cost."""
    class Streamed(ChatOpenAI):
        def _convert_chunk_to_generation_chunk(self, chunk, *args, **options):
            if chunk.get("provider"):
                hosts.append(chunk["provider"])
            if chunk.get("usage"):
                calls.append(("main model", chunk["usage"].get("cost")))
            return super()._convert_chunk_to_generation_chunk(chunk, *args, **options)

    def on_llm_new_token(self, token, *, run_id, **kwargs):
        if token and run_id not in self.spoken:
            self.spoken.add(run_id)
            first_words.append((self.now(), self.now() - self.model_started[run_id]))

    agent_app.chat_model = lambda model=llm.MODEL: Streamed(model=model, base_url=llm.BASE_URL, streaming=True, stream_usage=True,
                                            api_key=os.environ[llm.KEY_NAME], extra_body=llm.NO_REASONING)
    usage_log.Record.spoken = property(lambda self: self.__dict__.setdefault("_spoken", set()))
    usage_log.Record.on_llm_new_token = on_llm_new_token


def busy(steps, name):
    """Seconds during which at least one step of this kind was running. Steps can overlap."""
    total = end = 0
    for s in sorted((s for s in steps if s["step"] == name), key=lambda s: s["start"]):
        stop = s["start"] + s["seconds"]
        total += max(0, stop - max(s["start"], end))
        end = max(end, stop)
    return round(total, 2)


def percentile(values, p):
    """The smallest value that at least p% of the values do not exceed."""
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * p / 100) - 1)]


def summary(results):
    def row(name, values, note=""):
        print(f"{name:<34}{len(values):>4}" + "".join(f"{percentile(values, p):>8.1f}" for p in (50, 95, 99))
              + f"{max(values):>8.1f}{note}")
    statuses = Counter(r["status"] for r in results)
    print(f"{len(results)} questions: {dict(statuses)}\n\n{'seconds':<34}{'n':>4}     p50     p95     p99     max")
    row("whole answer (what users wait)", [r["seconds"] for r in results])
    spoke = [r for r in results if r["first_word"]]
    row("first word ready (not shown yet)", [r["first_word"] for r in spoke])
    row("  from final model call's start", [r["first_word_of_call"] for r in spoke])
    for kind in dict.fromkeys(r["kind"] for r in results):
        row(kind, [r["seconds"] for r in results if r["kind"] == kind])
    total = sum(r["seconds"] for r in results)
    print(f"\n{'step':<34}{'n':>4}     p50     p95     p99     max   share of all time")
    for step in dict.fromkeys(s["step"] for r in results for s in r["steps"]):
        if step != "agent":
            values = [busy(r["steps"], step) for r in results if any(s["step"] == step for s in r["steps"])]
            row(step, values, f"{sum(values) / total:>8.0%}")
    costs = [r["total_cost"] for r in results]
    print(f"\ncost: total ${sum(costs):.4f}, average ${sum(costs) / len(costs):.5f}, dearest ${max(costs):.5f}, "
          f"guardrails {sum(r['guard_cost'] for r in results) / sum(costs):.0%}, "
          f"replies without a cost {sum(r['no_cost_given'] for r in results)}")
    for name in ("searches", "results_checked", "results_withheld", "rerank_failures", "fast_calls", "router_failures", "model_calls",
                 "input_tokens", "output_tokens"):
        print(f"{name}: {sum(r[name] for r in results)}")


def main(name):
    out = RUNS / name
    out.mkdir(parents=True)  # fails if the name was used before, so runs are never mixed
    usage_log.LOG_FILE = out / "usage.jsonl"
    watch()
    stream_main_model()
    started = time.perf_counter()
    agent_app.get_agent(True, False)
    agent_app.build_keyword_indexes(agent_app.POLICY_PRODUCTS)
    print(f"Start-up, before the first question: {time.perf_counter() - started:.1f} s\n")
    results = []
    for n, (kind, chat) in enumerate(CHATS):
        for turn, question in enumerate(chat):
            calls.clear()
            first_words.clear()
            hosts.clear()
            error = answer = None
            try:
                answer = agent_app.ask(question, thread_id=f"chat-{n}")
            except Exception as problem:
                error = repr(problem)
            line = json.loads(usage_log.LOG_FILE.read_text().splitlines()[-1])
            spent, count = defaultdict(float), Counter(k for k, _ in calls)
            for call, cost in calls:
                spent[call] += cost or 0
            # The last reply with words is the answer. Earlier ones are remarks made before a search.
            word = first_words[-1] if first_words else (None, None)
            results.append(dict(line, kind="follow-up" if turn else kind, question=question, answer=answer,
                                problem=error, first_word=word[0], first_word_of_call=word[1],
                                hosts=list(dict.fromkeys(hosts)), answer_host=hosts[-1] if hosts else None,
                                cost=spent["main model"], guard_cost=spent["chat"], total_cost=sum(spent.values()),
                                calls=dict(count), no_cost_given=sum(c is None for _, c in calls)))
            (out / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
            print(f"{len(results):>2} {line['status']:<9}{line['seconds']:>5.1f} s  first word {word[0] or 0:>4.1f} s  "
                  f"${sum(spent.values()):.5f}  {question[:80]}" + (f"  {error}" if error else ""), flush=True)
    print()
    summary(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summary(json.loads((RUNS / args.name / "results.json").read_text()))
    else:
        main(args.name)
