# Insurance policy retrieval experiments

## Benchmark

The goal is to retrieve all facts needed for an answer and put useful evidence first. The pilot covers 10 reviewed questions from one ACKO Health III Platinum policy. The full index contains 10,345 policy chunks across 19 insurers. Each search starts with the known insurer, so only 135 ACKO chunks are eligible at baseline. This is a development set for raw search. Agent routing, agent-generated queries, guardrails and answer generation are outside this benchmark.

The judge always sees the original questions. All runs use Chroma, OpenAI text-embedding-3-small (1,536 dimensions), 1,000-character chunks with 150-character overlap, and four results per question. DeepEval 4.3.7 uses DeepSeek V4 Flash at temperature zero to judge both metrics. The same model generated the draft goldens. Scores are unweighted means across cases from one run per configuration. Contextual recall measures reference answer support. Contextual precision rewards ranking relevant chunks early.

## Results

| Run | Eligible chunks | Contextual recall | Change vs baseline | Contextual precision | Change vs baseline |
|---|---:|---:|---:|---:|---:|
| Baseline, insurer only | 135 | 65.00% | — | 43.33% | — |
| M1, insurer and policy wording | 60 | 69.00% | +4.00 pp | 35.83% | −7.50 pp |
| Q1, product name removed from query | 135 | 97.50% | +32.50 pp | 91.39% | +48.06 pp |

Changes are percentage points calculated before rounding. Preserve the original baseline for future runs.

## M1 — Restrict retrieval to policy wording

**Hypothesis.** Removing prospectuses might surface relevant policy clauses earlier. In the original domiciliary treatment search, the main clause ranked 15th. Removing prospectuses from that ranking moved it to fifth, still outside the first four.

**Method.** Added a fixed doc_type=wording predicate to each insurer filter in Chroma. Verified that all 40 returned chunks came from policy wording. Both runs used identical questions and reference answers. The application default remains insurer-only.

| Question | Recall, baseline → M1 | Precision, baseline → M1 |
|---|---:|---:|
| 1. Hospitalization expenses | 100% → 100% | 50% → 50% |
| 2. Domiciliary treatment | 0% → 40% | 0% → 25% |
| 3. Second opinion | 0% → 0% | 0% → 0% |
| 4. Preventive check-up | 100% → 100% | 58.33% → 50% |
| 5. Pre-existing diseases | 100% → 100% | 100% → 33.33% |
| 6. Excluded providers | 0% → 0% | 0% → 0% |
| 7. Premium grace period | 100% → 100% | 33.33% → 100% |
| 8. Portability | 100% → 100% | 91.67% → 100% |
| 9. Moratorium | 100% → 100% | 100% → 0% |
| 10. Claim registration | 50% → 50% | 0% → 0% |

**Findings.** Only question 2 gained recall. A definition ranked fourth, while the duration, written confirmation and reimbursement requirements were absent. The judge counted overlapping evidence twice in five verdicts, whereas the baseline judge assessed one sentence. Precision improved on three cases, declined on three and stayed flat on four. Question 7 moved the useful chunk from third to first. Question 9 lost a useful prospectus passage.

**Judge audit.** For question 9, the filtered results mention the moratorium heading but omit the 60-month rule. The recall judge awarded full credit while the precision judge rejected every chunk. Question 10 also received partial credit for grievance contacts. These are raw scores. Check individual facts consistently across both runs before claiming a recall gain.

**Decision.** Keep the baseline default. Test shorter queries with the original insurer filter first, then combine them with the wording filter to separate their effects. Before reporting a general improvement, freeze the best configuration and validate on unseen questions from additional insurers.

## Q1 — Remove redundant product names from search

**Hypothesis.** With only one product in the ACKO candidate set, the product name can favor general introductions over specific clauses. Removing it may improve retrieval without changing the index.

**Method.** A deterministic rule removed phrases such as “under my ACKO Health III policy” or substituted “the insurer” where a subject was needed. The search for question 2 became “What are the conditions for domiciliary treatment coverage?” Only retrieval queries changed from baseline. No extra model call, index rebuild or document-type restriction was used.

| Question | Recall, baseline → Q1 | Precision, baseline → Q1 |
|---|---:|---:|
| 1. Hospitalization expenses | 100% → 100% | 50% → 100% |
| 2. Domiciliary treatment | 0% → 75% | 0% → 100% |
| 3. Second opinion | 0% → 100% | 0% → 100% |
| 4. Preventive check-up | 100% → 100% | 58.33% → 100% |
| 5. Pre-existing diseases | 100% → 100% | 100% → 75% |
| 6. Excluded providers | 0% → 100% | 0% → 100% |
| 7. Premium grace period | 100% → 100% | 33.33% → 63.89% |
| 8. Portability | 100% → 100% | 91.67% → 91.67% |
| 9. Moratorium | 100% → 100% | 100% → 100% |
| 10. Claim registration | 50% → 100% | 0% → 83.33% |

**Evidence.** Recall rose on four questions and held steady on six. Precision improved on seven, held steady on two and declined on question 5, where the judge marked ranks 1 and 4 relevant. For question 2 the main passage moved from rank 15 to first. The top four still omitted the reimbursement-only requirement. Question 9 now contains the 60-month rule at rank 1. Question 10 includes the actual registration clause at rank 3.

**Independent check.** A complete reference passage occurred in a single top-four chunk for 8/10 questions versus 3/10 at baseline, after whitespace normalization. This exact-text check misses paraphrases and evidence split across chunks.

**Decision.** Keep Q1 as the leading pilot configuration. The rule was developed on this dataset. For insurers with several products, retain the product constraint to avoid mixing plans. Validate on unseen policies and questions before changing the agent. Compare M2 against both Q1 and baseline to isolate the extra effect of restricting document type.

## Résumé evidence

Built a DeepEval benchmark for insurance search and improved contextual recall from 65.0% to 97.5% and contextual precision from 43.3% to 91.4% on a 10-question, single-policy pilot by rewriting queries without re-indexing.


Built a DeepEval evaluation pipeline for a Chroma insurance search index spanning 10,345 chunks across 19 insurers. Benchmarked metadata filtering on 10 single-policy questions and identified a 7.5 percentage-point drop in contextual precision, informing the decision to retain broader retrieval.

For subsequent experiments, record the one change, the baseline and candidate scores, case-level regressions, judge errors, and rollout decision. Report final gains against the original baseline on the same held-out questions for both systems.

## Dataset expansion — before multi-insurer evaluation

Audited 64 PDFs (28 wordings, 27 prospectuses, 9 brochures) across 19 insurers and 29 products. All 2,893 page counts matched the manifest totals. Seven pages had no extractable text. Selected one version per product from 28 policy wordings and the HDFC ERGO prospectus. Care Supreme has different UINs for the wording and prospectus. HDFC ERGO and ICICI Lombard reference files have no manifest UIN, so keep source and digest for version identity.

| Split | Insurers | Products | Questions | Reference excerpts |
|---|---:|---:|---:|---:|
| Development | 11 | 16 | 120 | 135 |
| Held-out test | 8 | 13 | 80 | 90 |

The 200 cases cover benefits (36), claims (27), waiting periods (26), exclusions (21), limits (19), pre-existing conditions (16), renewal (15), numerical questions (15), two-passage questions (15) and comparisons (10). Each requested style accounts for 40 cases. The final topic distribution differs from the targets because generation prioritized support from the selected text. Both language styles and topic labels require judgment.

All 225 excerpts matched the normalized text on their cited pages. No exact duplicate questions, repeated identical passages or shared insurers between splits were found. Templated terms may still be similar across insurers. The second DeepSeek pass reported 140 keeps, 59 revisions and one flag. Seven targeted corrections including the flag were applied before export. Total provider-reported generation and review cost including the trial was about $0.0263.

The pilot scores above apply only to the 10 ACKO questions. The expanded development baseline below starts a separate series.

## B1 — Expanded development baseline

Use this run as the reference for development experiments. The earlier ACKO runs use different questions and cannot establish a gain or loss against B1. The 80 held-out cases remain unscored.

| Development group | Questions | Contextual recall | Contextual precision |
|---|---:|---:|---:|
| All | 120 | 81.39% | 59.95% |
| Single insurer, four chunks | 114 | 81.29% | 60.77% |
| Two insurers, eight interleaved chunks | 6 | 83.33% | 44.40% |

One run with original queries, known insurer filters, no product filter or reranker, text-embedding-3-small and DeepSeek V4 Flash. Each question contributes equally. The report verified the saved queries, expected answers, insurer order, verdict counts and averages. Reproduce the offline breakdown and scores.csv with `python evals/deepeval/report_development.py`.

Of 504 ranked passages, 80 came from other products under the same insurer, affecting 41 questions. This indicates a candidate for testing product-aware retrieval. It does not establish that each passage was irrelevant. Waiting-period questions scored 68.75% recall and 44.10% precision. Multi-section questions scored 72.22% and 41.67%.

Raw scores include 18 zero-recall and 21 zero-precision cases. Cases 017, 042, 056 and 067 received full recall but zero precision. In 017, the judge credited a 24-month exclusion as evidence for a 30-day waiting period. Review judge reliability before using changes for external claims. Keep the raw run intact.

## M1 — Known product and insurer on expanded development

**Question.** Does restricting each insurer lookup to the intended product improve retrieval? This experiment uses the product labels in the reference metadata. It evaluates search with correct routing supplied. The agent still uses its original search defaults. Product names can cover more than one UIN.

| Group | Cases | B1 recall | M1 recall | B1 precision | M1 precision |
|---|---:|---:|---:|---:|---:|
| All development | 120 | 81.39% | 80.56% | 59.95% | 61.02% |
| Previously included another product | 41 | 85.37% | 81.71% | 58.85% | 62.14% |
| Single insurer | 114 | 81.29% | 80.85% | 60.77% | 61.65% |
| Comparisons | 6 | 83.33% | 75.00% | 44.40% | 49.03% |

**Controls.** All 120 original questions, answers, judge settings and retrieval depths were unchanged. Each of the 126 lookups used exactly one insurer and its own known product. We reused baseline verdicts for the 78 cases with identical ranked inputs and rescored 42. Case 120 changed one same-product passage at rank 7 despite having no previous product mismatch. Its change should not be attributed to removing off-product passages.

**Outcome.** Off-product results fell from 80 of 504 (15.87%) to zero. On unrounded means, precision rose 1.06 percentage points (18 improved, 8 declined) and recall fell 0.83 points (4 improved, 5 declined). Within the 41 affected questions, precision rose 3.29 points and recall fell 3.66 points. Results are descriptive and include judge errors.

**Evidence audit.** In 008 the original judge credited National Mediclaim for a New National Parivar Mediclaim question. In 060 it credited Digit Health Insurance for a Digit Health Care Plus question. Both lost full recall after filtering. These two cases reveal missing evidence for the intended product and misleading credit in B1. In 015 three off-product passages were displaced and the intended waiting-period exceptions appeared at rank two. Its recall rose from zero to full credit.

**Decision.** Keep filtering available for confirmed products. Evaluate product recognition separately before changing the live agent. Check product identity in relevance judgments and compare both runs using the same revised rubric. Leave the 80 test questions untouched.

**Résumé evidence.** Evaluated product-aware retrieval on 120 development questions with known product labels, eliminating 80 off-product results across 504 retrieved passages and uncovering cross-plan false positives in LLM judging.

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

| Candidates per insurer | References hit / 135 | Questions hitting every reference / 120 | At least half of each reference / 120 | Every reference hit among 18 zero-recall questions |
|---:|---:|---:|---:|---:|
| 4 | 70 | 60 | 46 | 0 |
| 10 | 94 | 82 | 66 | 3 |
| 20 | 108 | 93 | 76 | 6 |
| 40 | 124 | 109 | 94 | 15 |

At 40, 11 of 18 baseline failures reached at least half of each reference. Cases 015, 098 and 104 still missed the reference. Among questions with two references, 9/15 hit both by 40 versus 4/15 by 20. Test reranking 20 and 40 candidates down to four per insurer, and compare latency and final judged scores before adopting a depth.

## R0 and R1 — Local BGE reranking

R0 reordered B1's four passages and improved contextual precision by 13.71 points. R1 selected four from eight per insurer, raising contextual recall by 4.58 points and precision by 16.02 points over B1. Median retrieval latency rose from 287 ms to 3,127 ms on local CPU. No live search settings changed.

## C0 and C1 — Cohere Rerank 5 Fast

Using BGE's exact candidate pools, C1 (8 → 4) reached 87.64% recall and 78.57% precision at an estimated 863 ms median. Quality is statistically tied with R1 and clearly above B1. No live search settings changed.

## C2 — Cohere with 20 candidates

C2 (20 → 4) reached 92.92% recall and 78.79% precision at an estimated 893 ms median. Recall is probably better than C1 and precision is unchanged. No live search settings changed.

## C3 — Product filter with Cohere

With the plan supplied by the benchmark, C3 reached 93.75% recall, 82.42% precision and 100% PMR at an estimated 892 ms median. All-reference hits rose from 81 to 90 against C2, with none lost. No live search settings changed.

## H1 — Hybrid search

Adding 20 BM25 candidates to C3 reached 95.56% recall and 85.22% precision at an estimated 955 ms median. All-reference hits rose from 90 to 103, with none lost. No live search settings changed.

## Final — Held-out test

One run on the 80 reserved questions: recall 73.75% to 93.12%, precision 50.83% to 83.31%. The set is now used and must not guide tuning.

## H2 — Plan name removed before reranking

On development, precision rose from 85.22% to 90.19% and recall from 95.56% to 97.50%. On the 80 held-out questions it later scored 97.50% recall and 92.06% precision.

## H3 — Five passages kept

Recall 98.13%, precision 89.86%, all references hit on 111 of 120 questions, up from 105. Scores were tied with four passages, so the retriever stays at four (H2).

## P1 — Parent-child chunking

Three parents reached 97.08% recall and 94.08% precision, a statistical tie with H2 at similar text length. On all 200 questions, precision was 95.44% against 90.94% for H2, and recall 96.58% against 97.50%. The precision gain is larger than chance and the recall change is not. Parent-child covered less reference text, so the choice is open.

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

The agent now uses H2 (`src/ai_security/search.py`) and the G4 instruction. Given the same question and plan, it returned the same four passages as H2 on all 190 single-insurer questions. `app_check.py` then ran the real agent on all 200 questions without supplying the plan, guardrails off. It searched the right plan on 200, hit every reference on 181 (H2 172, original search 92, though the app can search more than once), and had all expected numbers on 115 of 122 (113 and 88). Every question names its plan clearly.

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

Small to large, 95% range: recall +0.5 points (-0.5 to +1.8), precision +0.7 (-0.1 to +1.8).

The last three rows come from `rag_triad.py`, which wrote new answers for each setup. Chroma and Qdrant with small gave
identical passages on 199 of 200 questions, so their differences there, including faithfulness, are variation between
runs and not an effect of the database.

Decision: keep small. Large is clearly better alone, but keyword search and the reranker make up the difference.
The app now searches Qdrant because quality is equal and it can be hosted. Chroma stays as the local copy
(`VECTOR_DB=chroma`). Run with `qdrant_compare.py` (needs `qdrant-client`,
`QDRANT_URL` and `QDRANT_API_KEY`).
