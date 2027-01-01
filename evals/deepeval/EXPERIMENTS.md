# Experiment log

What was tried, in order, and what each test showed. The [summary](../../PROJECT_RESULTS.md) is shorter.

Scripts used only for finished experiments have been removed. They are in the git history up to commit `d86e1f5`, along with the commands to run them.

DeepSeek V4.1 Flash at temperature zero judged every score here, except G1, where Gemini did. Recall is DeepEval's contextual recall and precision is its contextual precision. Ranges in brackets are 95% paired intervals in percentage points.

## Pilot

Ten questions on one ACKO plan were used to set up the tests. They suggested that a plan's name in the query pulls up general introductions instead of the clause that answers the question. H2 tests that idea properly. The pilot is too small to report scores from.

## Dataset expansion — before multi-insurer evaluation

Audited 64 PDFs (28 wordings, 27 prospectuses, 9 brochures) across 19 insurers and 29 products. All 2,893 page counts matched the manifest totals. Seven pages had no extractable text. Selected one version per product from 28 policy wordings and the HDFC ERGO prospectus. Care Supreme has different UINs for the wording and prospectus. HDFC ERGO and ICICI Lombard reference files have no manifest UIN, so keep source and digest for version identity.

| Split | Insurers | Products | Questions | Reference excerpts |
|---|---:|---:|---:|---:|
| Development | 11 | 16 | 120 | 135 |
| Held-out test | 8 | 13 | 80 | 90 |

The 200 cases cover benefits (36), claims (27), waiting periods (26), exclusions (21), limits (19), pre-existing conditions (16), renewal (15), numerical questions (15), two-passage questions (15) and comparisons (10). Each requested style accounts for 40 cases. The final topic distribution differs from the targets because generation prioritized support from the selected text. Both language styles and topic labels require judgment.

All 225 excerpts matched the normalized text on their cited pages. No exact duplicate questions, repeated identical passages or shared insurers between splits were found. Templated terms may still be similar across insurers. The second DeepSeek pass reported 140 keeps, 59 revisions and one flag. Seven targeted corrections including the flag were applied before export. Total provider-reported generation and review cost including the trial was about $0.0263.

Twelve expected answers were corrected later, after checking failures against the policy pages (E1). All retriever scores in B1 to P1 use the corrected answers.

## Retriever steps at a glance (120 development questions)

| Run | Change | Recall | Precision |
|---|---|---:|---:|
| B1 | 4 closest chunks, insurer known | 71.4% | 63.7% |
| M1 | B1, only the right plan | 73.1% | 62.8% |
| R1 | B1, local BGE reranker, best 4 of 8 | 79.7% | 79.0% |
| C1 | Cohere reranker instead of BGE | 81.2% | 81.5% |
| C2 | Best 4 of 20 | 88.3% | 84.5% |
| C3 | Only the right plan | 88.8% | 87.1% |
| H1 | Keyword search added | 94.3% | 89.1% |
| **H2** | **Plan name hidden from the reranker** | **96.2%** | **94.8%** |
| H3 | H2, 5 passages kept | 96.9% | 95.4% |
| P1 | H2, parent-child chunks | 95.6% | 96.6% |

All 200 questions, B1 to the app's current search (H2 on Qdrant): recall 69.1% to 95.8% (+20.6 to +32.9), precision 60.8% to 95.5% (+29.2 to +40.2). On the 80 held-out questions: 65.6% to 95.1%, and 56.4% to 95.7%.

## B1 — Original search

Original questions, known insurer, no plan filter or reranker, text-embedding-3-small. 30 of the 120 questions had zero recall. Of 504 passages, 80 came from another plan of the same insurer, affecting 41 questions.

## M1 — Only the right plan

Wrong-plan passages fell from 80 to zero, but recall (-3.3 to +6.7) and precision (-4.5 to +2.5) did not clearly change. The filter alone does not bring the right clause into the top four. It was kept for confirmed plans, because text from the wrong plan can give a wrong answer.

## Product Match Rate audit — B1 vs M1

| Insurer | Baseline matches | Baseline rate | Known product rate |
|---|---:|---:|---:|
| Niva Bupa | 22/44 | 50.00% | 100% |
| Cholamandalam MS | 30/48 | 62.50% | 100% |
| National Insurance | 30/44 | 68.18% | 100% |
| Digit | 34/48 | 70.83% | 100% |
| SBI General | 32/44 | 72.73% | 100% |
| Six other development insurers | 276/276 | 100% | 100% |
| Total | 424/504 | 84.13% | 100% |

The filter gained 15.87 percentage points on individual passage matches. All passages matched the intended products for 79 of 120 questions at baseline and 120 of 120 with known products. Each comparison contributes eight passages. This is a controlled measurement using reference products, so live product detection still requires evaluation.

In both runs 23 matched Care Supreme passages used CHIHLIP27061V032627 while their references used CHIHLIP23128V012223. Another 96 matched passages had no manifest UIN (52 HDFC ERGO Optima Secure, 44 ICICI Lombard Complete Health Insurance). Only 385 of the 504 filtered passages had a verified matching UIN. Missing identifiers remain unknown. Product and version checks are separate from contextual relevance.

## D1 — Candidate depth before reranking

We captured 40 results per known insurer using each original development question, the B1 embedding model and no product filter. Six comparisons have two insurers, giving 126 searches and 5,040 candidate slots. We used prefixes of these rankings so the sets are nested. The first four differed from B1 in cases 039, 108 and 120. Rechecking the original B1 chunks gave the same all-reference hit classifications for those cases.

For each reference, count normalized word positions in matching runs of at least 12 consecutive tokens in chunks from the same PDF and page. Overlapping hits count once. A question clears a threshold only if every reference clears it. The 12-token threshold is a diagnostic choice. The reference windows include unrelated text, and other pages can support an answer. This measures reference overlap, not answer correctness or contextual recall.

| Candidates per insurer | References hit / 135 | Questions hitting every reference / 120 | At least half of each reference / 120 |
|---:|---:|---:|---:|
| 4 | 70 | 60 | 46 |
| 10 | 94 | 82 | 66 |
| 20 | 108 | 93 | 76 |
| 40 | 124 | 109 | 94 |

Among questions with two references, 9/15 hit both by 40 versus 4/15 by 20. Test reranking 20 and 40 candidates down to four per insurer, and compare latency and final judged scores before adopting a depth.

## R1 — Local BGE reranking

Keeping the best 4 of 8 raised recall by 8.3 points (+2.2 to +14.7) and precision by 15.3 (+9.1 to +22.0). Median search time rose from 287 ms to 3,127 ms on a local CPU.

## C1 — Cohere Rerank 5 Fast

Same candidates as R1. Quality is tied with BGE, at an estimated 863 ms.

## C2 — 20 candidates

Recall rose by 7.1 points (+2.1 to +12.5). Precision did not clearly change. About 893 ms.

## C3 — Plan filter with Cohere

Questions with every reference passage found rose from 81 to 90, with none lost. The judged gains are within chance. About 892 ms.

## H1 — Hybrid search

Adding 20 BM25 candidates raised recall by 5.6 points (+1.9 to +9.9). Questions with every reference passage found rose from 90 to 103, with none lost. About 955 ms.

## H2 — Plan name hidden from the reranker

Only the reranker's query changed: "In the Niva Bupa Aspire policy, what does 'Renewal' mean?" became "What does 'Renewal' mean?". Vector and keyword search still use the full question, and the plan filter still applies.

Precision rose by 5.8 points (+2.5 to +9.4), up on 26 questions and down on 6. The recall gain of 1.9 (-0.4 to +4.9) is within chance. 112 passages were swapped. Of those dropped, 58 contained the plan's name in their text, such as title pages and page headers. Of those that replaced them, 6 did.

## H3 — Five passages kept

Every reference passage was found for 111 of 120 questions, up from 105. Scores were tied with four passages, which cost less, so the app keeps four.

## P1 — Parent-child chunking

Three parents tied with H2 on recall (-5.0 to +3.8) and precision (-1.5 to +5.1) and covered less of the reference text. On the 80 held-out questions it scored 92.5% and 94.8%. Not adopted.

## G1 — Generator alone

The agent's instructions and Gemini 3.5 Flash-Lite answered the 120 development questions from chosen passages, with no retrieval or guardrails. With the right passages, 107 answers were marked correct (111 after reading the flagged ones), and 8 hit the three-round search limit and returned a generic apology. With unrelated passages from the same plan, none were invented, but 117 hit the limit and did not say that the answer was not found. The agent is unchanged.

## G2 — Generator alone, DeepSeek V4.1 Flash

Same 120 questions with the right passages. DeepSeek V4.1 Flash wrote and judged, so the scores are not directly comparable with G1. Faithfulness 0.98 (0.68 if claims the passage does not state count against it), answer relevancy 0.82, correctness 116 correct, 2 wrong, 2 incomplete, and no question hit the search limit. Hand checks found judge and reference errors: the discount answer in case 76 matches its table although it scored 0.62 for faithfulness, and the two "wrong" marks (cases 3 and 104) come from weak reference answers.

## G3 — Shorter-answer instruction

G2 plus `generator.py --concise`, in the test only. Answers fell from 265 to 150 words. Relevancy moved from 0.817 to 0.832, within chance (95% interval -0.019 to +0.049). Faithfulness and correctness were unchanged; the strict faithfulness count rose from 0.68 to 0.76. In the lowest answers read, the model still added a section of conditions the judge marked irrelevant. The agent is unchanged.

## G4 — Answer only what was asked

G2 plus `generator.py --only-asked`, in the test only. Relevancy rose from 0.817 to 0.859 (95% interval +0.002 to +0.082) and answers fell from 265 to 126 words. Faithfulness was unchanged and the strict count rose from 0.68 to 0.76. Correct answers went from 116 to 115: case 39 now says it was not found. This was the second wording tried on the same 120 questions, so it is not yet confirmed on the held-out set. The agent is unchanged.

## G5 — Held-out check of the shorter prompt, DeepEval metrics only

`generator_scores.py` ran both prompts on the 80 held-out questions and combined them with G2 and G4. DeepSeek V4.1 Flash wrote and judged. Strict means `penalize_ambiguous_claims=True`. Correctness was not measured.

| Before → after | Faithfulness | Faithfulness, strict | Answer relevancy |
|---|---:|---:|---:|
| 120 development | 0.979 → 0.982 | 0.675 → 0.757 | 0.817 → 0.859 |
| 80 held-out | 0.993 → 0.989 | 0.641 → 0.730 | 0.823 → 0.912 |
| All 200 | 0.985 → 0.985 | 0.661 → 0.746 | 0.820 → 0.880 |

The relevancy and strict gains on the held-out set are larger than chance (95% paired intervals +0.041 to +0.138 and +0.037 to +0.139). The agent is unchanged.

## T1 — RAG triad, original search against H2

`rag_triad.py` wrote new answers from the saved passages of both searches for all 200 questions, with the shorter-answer prompt. DeepSeek V4.1 Flash wrote and judged. Guardrails were off, and repeat searches returned the same passages.

| All 200 | Original search | H2 |
|---|---:|---:|
| Contextual relevancy | 0.337 | 0.424 |
| Faithfulness | 0.983 | 0.980 |
| Answer relevancy | 0.885 | 0.882 |
| Said "not found" near the start (text match) | 30 | 1 |
| All expected numbers in the answer (script, 122 questions with numbers) | 88 | 113 |

The contextual relevancy gain is larger than chance. Faithfulness and answer relevancy did not separate the two searches, because an honest "not found" scored well on both (0.98 and 0.93 on those 30 answers). The last two rows are script checks, not DeepEval metrics.

## A1 — H2 and the shorter-answer instruction in the app

The agent now uses H2 (`src/ai_security/search.py`) and the G4 instruction. Given the same question and plan, it returned the same four passages as H2 on all 190 single-insurer questions. `app_check.py` then ran the real agent on all 200 questions without supplying the plan, guardrails off. It searched the right plan on 200, hit every reference on 181 (H2 172, original search 92, though the app can search more than once), and had all expected numbers on 115 of 122. After the corrections in E1, the current app has them on 120 of 126, against 86 for the original search. Every question names its plan clearly.

Sections above that say the agent is unchanged describe the time of that experiment. Reruns of the generator and triad scripts use the agent's current instructions.

## V1. Qdrant and text-embedding-3-large (all 200 questions)

Search setup H2 with the plan supplied. Only the database, then only the embedding model, changes. Judge: DeepSeek V4.1 Flash.

| | Chroma, small | Qdrant, small | Qdrant, large |
|---|---:|---:|---:|
| Contextual recall | 96.0% | 96.0% | 96.5% |
| Contextual precision | 94.4% | 94.4% | 95.1% |
| Contextual relevancy | 0.413 | 0.418 | 0.417 |
| Faithfulness | 0.973 | 0.991 | 0.978 |
| Answer relevancy | 0.877 | 0.885 | 0.873 |
| Reference text in the final 4 | 172 | 172 | 173 |
| Reference text in the top 4 by meaning alone | 105 | 104 | 126 |
| Reference text in the top 20 by meaning alone | 172 | 172 | 178 |
| Same, after adding keyword search | 191 | 191 | 191 |
| Median vector search time | 16 ms | 325 ms | 326 ms |

Recall and precision here were measured before the corrections in E1.

Small to large, 95% range: recall +0.5 points (-0.5 to +1.8), precision +0.7 (-0.1 to +1.8).

The last three rows come from `rag_triad.py`, which wrote new answers for each setup. Chroma and Qdrant with small gave
identical passages on 199 of 200 questions, so their differences there, including faithfulness, are variation between
runs and not an effect of the database.

Decision: keep small. Large is clearly better alone, but keyword search and the reranker make up the difference.
The app now searches Qdrant because quality is equal and it can be hosted. Chroma stays as the local copy
(`VECTOR_DB=chroma`). Run with `qdrant_compare.py` (needs `qdrant-client`,
`QDRANT_URL` and `QDRANT_API_KEY`).

## E1. Correctness of the final answers (GEval)

`correctness.py` compares the answers saved by `app_check.py` with the expected answers. An answer passes if its main answer is right, even if one condition is missing. The judge was first tried on 10 real and 4 deliberately broken answers, three times each, and was right every time.

- First score: 187 of 200. Failures were read against the policy pages, and 12 expected answers turned out to be wrong or incomplete. They were corrected and every saved run was marked again. Mostly failures were checked, so this leans in the app's favour.
- After the corrections, four runs scored 195, 192, 192 and 191. The first and third used the same instructions, and 7 questions still changed between them. The second tried an instruction to keep the user's own words in searches, which made no measurable difference and was removed. The last is the current app.
- Remaining failures are mostly misread table rows or columns, lists split between chunks, and answers that leave out the main point.

## N1. Questions the documents do not answer (GEval)

`not_found.py` asks 30 questions three times: 20 with no answer in the documents and 10 controls that have one.

| Type | Before | After |
|---|---:|---:|
| Detail not in the documents | 26 of 30 | 29 of 30 |
| Question assumes a benefit that is not there | 15 of 15 | 15 of 15 |
| Plan not in the app | 15 of 15 | 15 of 15 |
| Controls | 29 of 30 | 30 of 30 |

Before, the app sometimes said "not covered" when the documents were silent, or said it found nothing without searching. Two instructions were added to the agent. Six weak questions, ten tries each, went from 44 to 57 of 60. Five of the 200 questions that looked worse scored 39 of 50 without the instructions and 40 of 50 with them, so there is no sign of a side effect overall, although one of them (148) fell from 6 to 3 of 10.

The instructions were written after seeing these questions fail, so new questions are needed for an independent check. A stricter reading by hand gives 52 → 57 of 60 instead of 56 → 59.
