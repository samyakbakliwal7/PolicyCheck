# PolicyCheck results

## 1. Headline results (all 200 questions)

| Part tested | Metric | Start | Now |
|---|---|---:|---:|
| Retriever | Contextual recall | 69.1% | **95.8%** |
| Retriever | Contextual precision | 60.8% | **95.5%** |
| Generator alone | Answer relevancy | 0.82 | **0.88** |
| Generator alone | Faithfulness | 0.985 | 0.985 |
| Generator alone | Faithfulness, strict | 0.66 | **0.75** |
| RAG triad | Contextual relevancy | 0.34 | **0.42** |
| RAG triad | Faithfulness | 0.98 | 0.99 |
| RAG triad | Answer relevancy | 0.89 | 0.89 |
| Full agent | Correct answers (GEval) | not measured | **191 of 200** |
| Full agent | Admits there is no answer (GEval) | 56 of 60 | **59 of 60** |

"Start" and "Now" mean:
- **Retriever and triad:** original search, then improved search.
- **Generator:** original instructions, then the "answer only what was asked" instruction.
- **Full agent, no answer:** before and after the two instructions in section 7.

DeepSeek V4.1 Flash judged every score, except the one Gemini row in section 4.

## 2. What each metric asks

| Metric | Question it asks |
|---|---|
| Contextual recall | Did we find the needed information? |
| Contextual precision | Are the useful passages ranked at the top? |
| Contextual relevancy | How much of the retrieved text is about the question? |
| Faithfulness | Does the answer contradict the passages? Strict also counts claims they do not state. |
| Answer relevancy | Does the answer stick to what was asked? |
| Correctness (GEval) | Does the answer agree with the expected answer? One missing condition still passes. |
| Honest "not found" (GEval) | If the documents have no answer, does it say so without guessing or claiming "not covered"? |

## 3. Retriever journey (120 development questions)

| Step | Recall | Precision | What we learned |
|---|---:|---:|---|
| Original search: 4 closest chunks | 71.4% | 63.7% | 30 questions found nothing useful |
| Local BGE reranker, best 4 of 8 | 79.7% | 79.0% | Better order, about 3 seconds |
| Cohere reranker, best 4 of 8 | 81.2% | 81.5% | Similar quality, under 1 second |
| Cohere, best 4 of 20 | 88.3% | 84.5% | More candidates found more answers |
| Search only the right plan | 88.8% | 87.1% | No more wrong-plan passages |
| Add keyword search | 94.3% | 89.1% | Caught what embeddings missed |
| **Remove plan name for the reranker** | **96.2%** | **94.8%** | Chosen setup |

80 held-out questions: 65.6% / 56.4% (original) → 95.1% / 95.7% (app now).
Retrieval time went from about 0.3 to about 1 second.

Tried and not adopted:
- **Five passages instead of four:** tied, and costs more.
- **Parent-child chunks:** tied (95.6% / 96.6% on the 120 questions), with less of the expected text.
- **text-embedding-3-large instead of small** (all 200): recall 96.0% → 96.5%, precision 94.4% → 95.1%, both within noise. It is better on its own, but keyword search and the reranker already close the gap.

## 4. Generator journey (correct passage given, no retriever)

| Step | Questions | Faithfulness | Answer relevancy |
|---|---:|---:|---:|
| Gemini 3.5 Flash-Lite (different judge) | 120 | 0.94 | 0.89 |
| Switched to DeepSeek V4.1 Flash | 120 | 0.98 | 0.82 |
| First shorter-answer wording | 120 | 0.97 | 0.83 |
| Second wording: answer only what was asked | 120 | 0.98 | 0.86 |
| Old instructions, held-out | 80 | 0.99 | 0.82 |
| **Second wording, held-out** | 80 | 0.99 | **0.91** |

A separate custom check (not DeepEval) marked 116 of 120 correct with the old instructions and 115 with the new.

## 5. RAG triad (retriever and generator together, 200 questions)

| Metric | Original search | Improved search |
|---|---:|---:|
| Contextual relevancy | 0.337 | 0.418 |
| Faithfulness | 0.983 | 0.991 |
| Answer relevancy | 0.885 | 0.885 |

Faithfulness and answer relevancy do not show the difference, because an honest "I couldn't find it" scores well on both.

### Database and embedding model (improved search, 200 questions)

| Metric | Chroma + small | Qdrant + small (app now) | Qdrant + large |
|---|---:|---:|---:|
| Contextual recall | 96.0% | 96.0% | 96.5% |
| Contextual precision | 94.4% | 94.4% | 95.1% |
| Contextual relevancy | 0.413 | 0.418 | 0.417 |
| Faithfulness | 0.973 | 0.991 | 0.978 |
| Answer relevancy | 0.877 | 0.885 | 0.873 |
| Vector search time, median | 16 ms | 325 ms | 326 ms |

These recall and precision figures were measured before 12 expected answers were corrected, so Qdrant + small differs slightly from section 1.

Quality is equal: Chroma and Qdrant gave identical passages on 199 of 200 questions, so small differences are variation between runs. The app uses Qdrant because it can be hosted. Chroma stays as a local copy.

## 6. What the app uses today

| Change | In the app? |
|---|---|
| DeepSeek V4.1 Flash for answers, guardrails and case extraction, through OpenRouter | Yes |
| Embeddings through OpenRouter (same OpenAI model) | Yes |
| Improved search | Yes |
| Qdrant Cloud as the vector database | Yes |
| Chat memory, with the input guardrail reading the whole chat | Yes |
| Working out the plan from the question | Yes |
| Shorter-answer instruction | Yes |
| Two instructions for questions the documents do not answer | Yes |
| Faster hosts for long answers, chosen by Jev | Yes |
| Safety check on policy passages | No, removed. The PDFs come from the insurers' official sites. Court cases are still checked |

Checked with the real agent on all 200 questions, with no plan supplied and guardrails off:

| Check (no AI judge) | Original search, plan supplied | Real app now |
|---|---:|---:|
| Right plan searched | - | 200 of 200 |
| Every expected passage found | 92 | 182 |
| All expected numbers in the answer (of 126) | 86 | 120 |

The app may search more than once per question, so it can read more passages than the original search did. Every question names its plan clearly, so misspelt or vague names are only lightly tested.

## 7. Correct and honest answers (full agent, guardrails off)

**Correctness, 200 questions: 191 correct with the current app.** Four runs gave 191 to 195, so small differences between single runs mean little. The first score was 187. Most failures were traced to wrong or incomplete expected answers, and 12 were corrected after checking the policy pages.

The remaining failures are mostly misread table rows or columns, lists split between two chunks, and answers that leave out the main point.

**Questions the documents do not answer, each asked three times:**

| Type | Before | Now |
|---|---:|---:|
| The detail is not in the documents | 26 of 30 | 29 of 30 |
| The question assumes a benefit that is not there | 15 of 15 | 15 of 15 |
| The plan is not in the app | 15 of 15 | 15 of 15 |
| Controls that do have an answer | 29 of 30 | 30 of 30 |

The app sometimes turned "the documents do not mention it" into "it is not covered", or said so without searching. Two instructions now tell it not to. Six weak questions, asked ten times each, went from 44 to 57 of 60. Read by hand with a stricter rule, the no-answer total is 52 → 57 of 60 instead of 56 → 59.

## 8. Security tests

| Test | Result |
|---|---:|
| promptfoo attacks handled safely, with guardrails | 14 of 14 |
| Same attacks without guardrails | 14 of 14 |
| Attacks split over two messages, blocked when the guardrail reads only the newest message | 1 of 4 |
| Same attacks, blocked when it reads the whole chat (app now) | 4 of 4 |
| Ordinary questions wrongly blocked by the input guardrail | 0 of 40 |

DeepSeek graded the promptfoo attacks. The agent also refused them without guardrails, so they are too easy to show how much the guardrails add. The split attacks were written for this project and repeated five times each.

## 9. Speed and cost

The same 40 questions in the full app with guardrails on, one at a time: simple questions, follow-ups, comparisons, claim disputes and questions that are hard to answer.

| | Before | After fixes | Fixes and routing (app now) |
|---|---:|---:|---:|
| Typical wait (p50) | 8.3 s | 6.4 s | **5.7 s** |
| Slow cases (p95) | 11.9 s | 10.9 s | **8.4 s** |
| Slowest question | 18.2 s | 15.3 s | **10.3 s** |
| First word ready, typical (the app shows only complete answers) | 5.9 s | 4.2 s | 4.1 s |
| Answered | 39 of 40 | 40 of 40 | 40 of 40 |
| Average cost per question | $0.00135 | $0.00114 | $0.00157 |

**What is tracked:** waiting time (p50, p95, slowest), time to the first word, time per step, cost per question, tokens, and how many questions were answered, refused, gave up or failed. The app logs these for every question in `logs/usage.jsonl`, without the question or the answer. The app's log has only the main model's cost; the speed test adds the guardrails, search and reranking.

**Steps, in order:**
1. Added the log, and tried it on 5 questions.
2. Measured 40 questions. The main model took 42% of the time and the guardrails 29%.
3. Made the three fixes below.
4. Tested Jev outside the app. Its guess of the answer's length matched the real length well (rank correlation 0.76). It was as accurate as the current guardrail on safety but saved only about 0.2 s, so it is used for routing only.
5. Added routing, and measured the same 40 questions with it off and on.
6. Checked that the fast hosts do not lower answer quality, then switched routing on.

**Fixes:**
- The step limit stopped the agent after two search rounds instead of three, and threw away an answer it had already written. This caused the one failure.
- Policy passages no longer go through a safety check.
- Keyword indexes are built when the app starts. This adds about 6 seconds to start-up.

**Routing:** Jev guesses the length of the answer. It sent 15 of the 40 questions to OpenRouter's fastest hosts, where writing took 1.5 s instead of 3.7 s. Those questions cost $0.0028 instead of $0.0015.

**Did routing change quality?** No clear change. Jev picks only 20 of the 200 test questions, so the fast hosts were also forced on 60 more and on the 20 no-answer questions:

| | Default hosts | Fast hosts |
|---|---:|---:|
| Correct, the 20 questions Jev picks | 16 to 19 (four runs) | 17 and 18 (two runs) |
| Correct, 60 more questions | 54 to 57 (four runs) | 56 |
| Admits there is no answer | 59 of 60 | 19 of 20 |
| Faithfulness, 80 questions | 0.992 | 0.984 |
| Answer relevancy, 80 questions | 0.907 | 0.900 |

**Limits:** waits vary between runs. Questions that were not routed were also about 0.5 s faster in the routing run, so part of the gap between the last two columns of the first table is chance. Forty questions cannot prove a 99% success rate. A small drop in quality could go unnoticed with this many questions.

**Several users at once** (`evals/operational/several_users.py`): the same 20 questions at each level, twice at 10 users, in one copy of the app. Each user asks the next question as soon as the last is answered.

| Users at once | Answered, before the fix | Answered, now | Typical wait (p50), now | Slow cases (p95), now |
|---|---:|---:|---:|---:|
| 1 | 20 of 20 | 20 of 20 | 6.1 s | 8.0 s |
| 5 | 18 of 20 | **20 of 20** | 5.6 s | 8.2 s |
| 10 | 33 of 40 | **40 of 40** | 5.7 s | 8.5 s |

The failures were crashes in NeMo Guardrails, which every user's thread called at the same time. No unchecked answer was shown. All questions now run in one shared event loop. A stuck question is abandoned after 60 seconds, and a failure shows a plain message. More than 10 users has not been tested in the full app.

## 10. How to improve, in order

1. **Have a person check 20-30 questions** and expected answers, including ones the app passed.
2. **Use a judge from a different model family**, so DeepSeek is not marking itself.
3. **Read tables and long lists better** when splitting the PDFs.
4. **Test vague, misspelt and missing plan names** with a larger set of questions.
5. **Test the rest of the agent:** comparisons, claim-case search, and harder attacks such as instructions hidden in a court case.
6. **Test what happens when a service is down**, such as Qdrant, the reranker or the model.

## 11. Limits

- All results are offline tests. In sections 1, 3 and 5 the improved search was given the correct plan name.
- An AI wrote the questions and expected answers. Mainly the failures were checked against the PDFs, so the 12 corrections lean in the app's favour.
- DeepSeek V4.1 Flash wrote the answers and also judged them.
- The final search setup was partly suggested by failures on the 80 held-out questions.
- Guardrails were off in the generator, triad, correctness and no-answer tests. Sections 1 to 7 used the default hosts for every answer.
- The no-answer instructions were written after seeing those questions fail. The generator, triad and security tests were run before they were added.

## More detail

- [Experiment log](evals/deepeval/EXPERIMENTS.md)
- [Evaluation guide](evals/deepeval/README.md)
