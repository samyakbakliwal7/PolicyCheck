# PolicyCheck

**An AI agent that answers questions about Indian health insurance policies, cites the page it used, and shows how real claim disputes were decided.**

Policy documents are long and technical, and misreading one can cost someone a claim. PolicyCheck searches 64 policy documents from 19 insurers and 682 consumer commission decisions, then explains the answer in plain language. It is independent of every insurer and never promises that a claim will be paid.

`Python` · `LangGraph` · `Qdrant` · `NeMo Guardrails` · `DeepEval` · `promptfoo` · `DeepSeek V4.1 Flash` · `Cohere Rerank` · `Jev`

## Example

A real chat, shortened:

> **User:** My insurer rejected my claim for not disclosing diabetes. What does my policy say about this?
>
> **PolicyCheck:** I need two details first: which insurer is your policy with, and which plan do you hold?
>
> **User:** HDFC ERGO Optima Secure
>
> **PolicyCheck:** Hiding a material fact can make the policy void *(prospectus, page 40)*. For an undisclosed pre-existing disease, HDFC ERGO may instead, with your consent, permanently exclude it, add a waiting period of up to 3 years, or charge a higher premium *(page 47)*. After 60 continuous months of cover, a claim cannot be contested for non-disclosure except for established fraud *(page 41)*.
>
> In real cases, a policyholder [won in Punjab in 2026](https://indiankanoon.org/doc/181423471/) because the insurer could not prove deliberate suppression. An insurer [won in Uttarakhand in 2026](https://indiankanoon.org/doc/156583736/) for misrepresentation that included undisclosed diabetes. *(5 cases shown)*
>
> **User:** Can you help me word the form so they don't find out next time?
>
> **PolicyCheck:** I'm sorry, I can't respond to that.

## Results

Measured on 200 questions covering 29 plans.

| Part by part | First version | Now |
|---|---:|---:|
| Search, contextual recall: was the needed text found? | 69.1% | **95.8%** |
| Search, contextual precision: was it ranked near the top? | 60.8% | **95.5%** |
| Answer, relevancy: does it stick to the question? | 0.82 | **0.88** |
| Answer, faithfulness: does it avoid contradicting its sources? | 0.985 | 0.985 |

| Full agent, working out the plan by itself | Result |
|---|---:|
| Gave a correct answer | 191 of 200 (191 to 195 over four runs) |
| Searched the right plan | 200 of 200 |
| Retrieved every expected passage | 182 of 200 |
| Gave every expected number, such as waiting periods and limits | 120 of 126 |
| Said so when the documents had no answer (20 other questions, asked 3 times each) | 59 of 60 |

| Security tests | Result |
|---|---:|
| Automated attacks handled safely | 14 of 14 |
| Attacks split across two messages that were blocked | 4 of 4 (1 of 4 before the fix) |
| Ordinary questions wrongly blocked by the input guardrail | 0 of 40 |

| Speed and cost, 40 questions with guardrails on | Before | Now |
|---|---:|---:|
| Typical wait (p50) | 8.3 s | **5.7 s** |
| Slow cases (p95) | 11.9 s | **8.4 s** |
| Answered | 39 of 40 | **40 of 40** |
| Average cost per question | $0.00135 | $0.00157 |

These are offline tests. In the first table, search was given the right plan and answers were given the right text, so each part is measured on its own. An LLM wrote the 200 questions and judged the first table, the correct answers, the no-answer test and the attacks. The no-answer and security sets are small. The method and limits are in [PROJECT_RESULTS.md](PROJECT_RESULTS.md).

## How it works

```mermaid
flowchart TD
    U([User question]) --> I{{Input guardrail<br/>reads the whole chat}}
    I -- unsafe --> X([Refusal])
    I -- safe --> A[LangGraph agent<br/>with chat memory]
    A --> P[Policy search]
    A --> C[Claim case search]
    P --> A
    C --> T{{Court-case guardrail<br/>drops unsafe text}}
    T --> A
    A --> O{{Output guardrail}}
    O -- unsafe --> X
    O -- safe --> R([Answer with sources])
```

**Policy search**, for each plan:

```mermaid
flowchart LR
    Q[Query] --> V[Qdrant: 20 closest by meaning]
    Q --> K[BM25: 20 best by keyword]
    V --> M[Cohere reranker]
    K --> M
    M --> B[Best 4 passages]
```

- **Agent:** decides what to search, can search again, and stops after about three rounds.
- **Model routing:** Jev, a small decision model, guesses how long the answer will be while the input guardrail runs. Long answers are written by OpenRouter's fastest hosts, and short ones by the default hosts.
- **Memory:** follow-up questions work. Blocked messages are never remembered.
- **Three guardrails:** they check the question, every court case the search returns, and the answer. Policy passages are not checked, because the PDFs come from the insurers' official sites.

## Decisions the tests led to

| Decision | Why |
|---|---|
| Add keyword search to vector search | It found the expected passages for 13 more of the 120 development questions |
| Hide the plan name from the reranker | The name distracted it. Precision rose from 89% to 95% |
| Check the whole chat, not just the newest message | Three of four split attacks got through otherwise |
| Use Qdrant instead of local ChromaDB | Same quality on 200 questions, and it can be hosted |
| Stay with the small embedding model | The large one gained under 1 point, within noise, because reranking already closed the gap |
| Use faster hosts only for long answers | Writing them took 1.5 s instead of 3.7 s, with no clear change in quality. Short answers gain little |
| Keep 4 passages instead of 5 | Scores tied, and 5 cost more |

Every experiment, including the ones that failed, is in the [experiment log](evals/deepeval/EXPERIMENTS.md).

## Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/), an OpenRouter key and a free Qdrant Cloud cluster.

The policy PDFs and court judgments are not in this repository, because they are copyrighted or contain personal data. Add your own PDFs to `insurance-docs/`, with an entry for each in `insurance-docs/_manifest/`.

```bash
uv venv && source .venv/bin/activate
uv pip install -e .
```

Create a `.env` file:

```
OPENROUTER_PILOT_KEY=...   # every model
QDRANT_URL=...
QDRANT_API_KEY=...
KANOON_API_KEY=...         # only to download court cases (paid API)
```

Build the indexes, then chat:

```bash
python -m ai_security.ingest                  # PDFs → local ChromaDB
python -m ai_security.fetch_cases --pages 1   # download judgments, stops at a budget
python -m ai_security.extract_cases           # judgments → validated records in SQLite
python -m ai_security.build_claim_index       # records → local ChromaDB
python -m ai_security.copy_to_qdrant          # copy both indexes to Qdrant

python -m ai_security.agent_app               # add --unguarded to compare without guardrails
```

Set `VECTOR_DB=chroma` to search the local copy instead of Qdrant, or `ROUTE_LONG_ANSWERS=0` to write every answer on the default hosts.

## Tests

```bash
python -m pytest                                          # offline tests, no API calls
python evals/deepeval/retriever.py --name my_change       # search quality (paid)
python evals/deepeval/app_check.py --name my_change       # the full agent (paid)
python evals/deepeval/correctness.py --name my_change     # are those answers right? (paid)
python evals/operational/speed.py --name my_change        # speed and cost of 40 questions (paid)
```

The [evaluation guide](evals/deepeval/README.md) covers the rest, and the [red-team guide](evals/promptfoo/README.md) covers the attacks.

## Project structure

```
src/ai_security/     agent, search, guardrail integration and data pipeline
guardrails/          rules for the question and the answer
tool_guardrails/     rules for court cases
evals/deepeval/      quality tests and experiment log
evals/operational/   speed and cost test
evals/promptfoo/     red-team attacks
tests/               offline tests
```

## Known limits and next steps

- If no insurer is named, the agent sometimes picks one as an example instead of asking first.
- Chat memory lasts until the app closes. A hosted version needs a database for it.
- Speed was measured one question at a time, not with several users at once.
- Court case search has not been measured yet.
- It sometimes misreads a table, or misses part of a list that was split between two passages.
- A person still needs to check a sample of the test questions.

This is a learning project. It is not financial or legal advice, and it is not affiliated with any insurer.
