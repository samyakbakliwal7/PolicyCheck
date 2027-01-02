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

| 10 users at once, 40 questions | Before the fix | Now |
|---|---:|---:|
| Answered | 33 of 40 | **40 of 40** |
| Typical wait (p50) | 6.1 s | 5.7 s |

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
- **Several users at once:** every question runs in one shared event loop, because the guardrail library crashes when threads share it. A question joins the chat memory only after the user has seen its answer.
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

This is a learning project. It is not financial or legal advice, and it is not affiliated with any insurer.
