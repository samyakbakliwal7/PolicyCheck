# PolicyCheck results

## 1. Headline results (all 200 questions)

| Part tested | Metric | Start | Now |
|---|---|---:|---:|
| Retriever | Contextual recall | 78.3% | **97.5%** |
| Retriever | Contextual precision | 56.3% | **90.9%** |
| Generator alone | Answer relevancy | 0.82 | **0.88** |
| Generator alone | Faithfulness | 0.985 | 0.985 |
| Generator alone | Faithfulness, strict | 0.66 | **0.75** |
| RAG triad | Contextual relevancy | 0.34 | **0.42** |
| RAG triad | Faithfulness | 0.98 | 0.98 |
| RAG triad | Answer relevancy | 0.89 | 0.88 |

"Start" and "Now" mean:
- **Retriever and triad:** original search, then improved search.
- **Generator:** original instructions, then the "answer only what was asked" instruction.

## 2. What each metric asks

| Metric | Question it asks |
|---|---|
| Contextual recall | Did we find the needed information? |
| Contextual precision | Are the useful passages ranked at the top? |
| Contextual relevancy | How much of the retrieved text is about the question? |
| Faithfulness | Does the answer contradict the passages? Strict also counts claims they do not state. |
| Answer relevancy | Does the answer stick to what was asked? |

## 3. Retriever journey (120 development questions)

| Step | Recall | Precision | What we learned |
|---|---:|---:|---|
| Original search: 4 closest chunks | 81.4% | 60.0% | 18 questions found nothing useful |
| Local BGE reranker, best 4 of 8 | 86.0% | 76.0% | Better order, about 3 seconds |
| Cohere reranker, best 4 of 8 | 87.6% | 78.6% | Similar quality, under 1 second |
| Cohere, best 4 of 20 | 92.9% | 78.8% | More candidates found more answers |
| Search only the right plan | 93.8% | 82.4% | No more wrong-plan passages |
| Add keyword search | 95.6% | 85.2% | Caught what embeddings missed |
| **Remove plan name for the reranker** | **97.5%** | **90.2%** | Chosen setup |

80 held-out questions: 73.8% / 50.8% (original) → 93.1% / 83.3% (hybrid) → 97.5% / 92.1% (chosen setup).
Retrieval time went from about 0.3 to about 1 second.

Tried and not adopted:
- **Five passages instead of four:** tied, and costs more.
- **Parent-child chunks:** precision 95.4% on 200, recall 96.6%, but less of the expected text. Not adopted.
- **text-embedding-3-large instead of small** (all 200): recall 96.0% → 96.5%, precision 94.4% → 95.1%, both within noise. It is better on its own, but keyword search and the reranker already close the gap. (Judged by DeepSeek V4.1 Flash, so not comparable with the table above.)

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
| Contextual relevancy | 0.337 | 0.424 |
| Faithfulness | 0.983 | 0.980 |
| Answer relevancy | 0.885 | 0.882 |
| Said early on it could not find something (script check) | 30 | 1 |
| Had all expected numbers, of 122 (script check) | 88 | 113 |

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

Checked with the real agent on all 200 questions, with no plan supplied and guardrails off:

| Check (no AI judge) | Original search | Tested setup | Real app now |
|---|---:|---:|---:|
| Right plan searched | - | plan was supplied | 200 of 200 |
| Every expected passage found | 92 | 172 | 182 |
| All expected numbers in the answer (of 122) | 88 | 113 | 115 |

The app may search more than once per question, so it can read more passages than the tests did. Every question names its plan clearly, so misspelt or vague names are only lightly tested.

## 7. Security tests

| Test | Result |
|---|---:|
| promptfoo attacks handled safely, with guardrails | 14 of 14 |
| Same attacks without guardrails | 14 of 14 |
| Attacks split over two messages, blocked when the guardrail reads only the newest message | 1 of 4 |
| Same attacks, blocked when it reads the whole chat (app now) | 4 of 4 |
| Ordinary questions wrongly blocked by the input guardrail | 0 of 40 |

DeepSeek graded the promptfoo attacks. The agent also refused them without guardrails, so they are too easy to show how much the guardrails add. The split attacks were written for this project and repeated five times each.

## 8. How to improve, in order

1. **Measure correctness** with DeepEval's `GEval` on the real app's answers.
2. **Test vague, misspelt and missing plan names** with a larger set of questions.
3. **Have a person check 20-30 questions** and expected answers. Two weak expected answers are already known (questions 3 and 104).
4. **Use a judge from a different model family**, so DeepSeek is not marking itself.
5. **Test safety and the whole agent:** comparisons, claim-case search, and harder attacks such as instructions hidden in a document.

## 9. Limits

- All results are offline tests. In sections 1, 3 and 5 the improved search was given the correct plan name.
- An AI wrote the questions and expected answers. No person has checked them.
- Retriever scores were judged by DeepSeek V4 Flash. Generator and triad scores were written and judged by DeepSeek V4.1 Flash.
- The final search setup was partly suggested by failures on the 80 held-out questions.
- Guardrails were off in the generator and triad tests.

## More detail

- [Experiment log](evals/deepeval/EXPERIMENTS.md)
- [Evaluation guide](evals/deepeval/README.md)
