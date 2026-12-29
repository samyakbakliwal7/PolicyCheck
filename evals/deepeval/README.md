# ACKO Health III pilot

Run from the repository root after the editable install. The generator reads ten clauses directly from the ACKO Platinum policy wording PDF. It never queries Chroma. The resulting reference passages are for review and must stay separate from actual retrieval results.

```bash
python evals/deepeval/generate_goldens.py --dry-run
python evals/deepeval/generate_goldens.py --limit 1
python evals/deepeval/generate_goldens.py
```

Generation sends uncached clauses to DeepSeek V4.1 Flash via OpenRouter using OPENROUTER_PILOT_KEY from .env. Each golden can involve multiple billed requests. Existing drafts are reused by section number. Move the drafts aside before changing policy versions or regenerating.

Review each JSON file in datasets/drafts against the PDF. Check time limits, conditions and exceptions. Edit answers where necessary, then rebuild datasets/acko_goldens.json offline with the following command. This overwrites the combined file. Both drafts and the combined dataset stay local because they contain policy text.

```bash
python evals/deepeval/generate_goldens.py --assemble
```

For retrieval evaluation, send only the question to the retriever. Preserve the returned order for contextual precision. Use expected_output as the reference answer for both metrics.

## Inspect retrieval

Run `python evals/deepeval/inspect_retrieval.py --case 1` to embed one question with OpenAI and save the ranked results in `datasets/acko_retrieval_1.json`. Choose a case from 1 to 10. The search uses the verbatim question and the golden's insurer filter, before agent query rewriting or tool-result checks. Only the question is embedded. The expected answer is included for inspection after retrieval.

## Retrieval baseline

Run `python evals/deepeval/baseline.py` for the ten cases or add `--limit 1` to start with the first. Each new case embeds the query and sends the question, reference answer and ranked policy excerpts to DeepSeek V4.1 Flash for judging, all through OpenRouter. No agent response is generated.

Each run under datasets/ stores the goldens and configuration in snapshot.json, retrieval results and verdicts in case_N.json, and mean scores in summary.json. Existing cases are reused. Use a new name such as `--run experiment_01` for any change to the search, index or judge. Compare the same cases and inspect verdicts, especially where the two metrics disagree.

The original 10-case baseline averaged 65% contextual recall and 43.33% contextual precision. Case 10 received partial recall credit for grievance contacts despite missing the claim registration instructions. Treat this as a judge error when interpreting the raw results.

## Metadata experiment

See the [experiment log](EXPERIMENTS.md) for the comparison, limitations and résumé evidence. From the project root, run the following after generating the baseline. The first command uses paid APIs for uncached cases. The second compares saved runs offline.

```bash
python evals/deepeval/baseline.py --run m1_wording --doc-type wording
python evals/deepeval/compare_runs.py baseline m1_wording
```

## Q1 query rewriting

Run `python evals/deepeval/baseline.py --run q1_rewrite --rewrite` for the ACKO pilot. Uncached cases use the same paid APIs as baseline. The rewrite is specific to the single ACKO product. The original question stays in the DeepEval input and the rewritten text is saved as retrieval_query. Compare offline with `python evals/deepeval/compare_runs.py baseline q1_rewrite`.

## Multi-insurer benchmark

The frozen expansion is under `datasets/expanded/`. Use `development/goldens.json` (120) for iteration. Reserve `test/goldens.json` (80) for final evaluation after freezing the retriever. The CLI intentionally omits the test split. The ACKO pilot and the 19 offline starter examples are separate. Do not add them to the 200 or train on the starter test cases, which use overlapping passages.

The input is the original question. The expected output and context are references for evaluation only. The retriever receives the question and the known insurer filters. Keep product names in queries because some insurers have multiple plans. Each single-insurer search returns four results. For the ten comparison cases, retrieve four per insurer and interleave by rank. Report comparisons separately because they have twice the evidence budget. Each reference has its own file, page, product, insurer, document type, UIN when available and PDF digest in additional_metadata.references.

### Offline checks

Run from the root of the editable checkout with the original local PDFs and cached runs.

```bash
python evals/deepeval/audit_sources.py
python evals/deepeval/expand.py
python evals/deepeval/check_expansion.py
python evals/deepeval/baseline.py --dataset development --dry-run
```

The audit caches text by PDF digest. The allocation uses the original 64-file inventory order saved in sources.json, a fixed seed and topic-based passage selection. Do not reuse the cache for a changed corpus. The pilot's source pages are excluded by file and page. The independently checked starter can be rebuilt with curated.py.

### Generation and review

The following commands use metered APIs for missing batches and send selected excerpts to OpenRouter. Both passes use DeepSeek V4.1 Flash. The frozen dataset and all scores recorded before 29 December 2026 used V4 Flash. The review is a separate call by the same model, not an independent human audit. Corrections in review_fixes.py belong to this frozen run only. Recheck them if regenerating. References, generated drafts and judge outputs stay local under the ignored datasets directory.

```bash
python evals/deepeval/expand.py --generate
python evals/deepeval/review_expansion.py --review
python evals/deepeval/check_expansion.py
```

The optional generation limit counts five-case batches. The second pass can narrow a question to a supported topic. Style labels record the requested style. Some Hinglish questions have Hinglish answers. Review tables, rider scope, duplicated standard policy clauses and variant-specific limits before relying on a score. The reviewer uses source excerpts, so a date or exclusion on an adjacent page can be missed.

A live development baseline uses `python evals/deepeval/baseline.py --dataset development` and writes to expanded/runs/baseline. This incurs separate embedding and judging charges.

### Known-product experiment

After completing the expanded baseline, run the following from the repository root. The first command embeds uncached queries and uses paid judging for changed results. The reports are offline.

```bash
python evals/deepeval/baseline.py --dataset development --run m1_product --product-filter
python evals/deepeval/report_development.py
python evals/deepeval/report_development.py --run m1_product
python evals/deepeval/compare_products.py
```

The run uses the product supplied for each insurer in the golden metadata. It does not evaluate product identification. Identical baseline inputs reuse their saved verdicts. The paired scores and changes are saved in datasets/expanded/runs/m1_product/paired.csv.

### Product Match Rate

The development report calculates the fraction of ranked passages whose exact (insurer, product) pair occurs in the case references. Each retrieved passage counts once, including eight for comparisons and four for single-insurer questions. Source filenames map to the audited PDF catalog. The report checks the order of insurer results separately. The metric uses no judge and measures neither answer support nor version correctness.

Run the three offline reports above to refresh product_match.json (counts, insurer breakdown and version diagnostics), scores.csv (per question) and paired.csv (before and after). The version diagnostics count only product-matched passages and separate known UIN conflicts from missing UINs.

## Candidate depth

Run `python evals/deepeval/depth.py --capture` to embed the 120 development questions once and save the top 40 candidates per insurer. This uses OpenAI when uncached. Run `python evals/deepeval/depth.py` for offline analysis of the cached rankings. Files under datasets/expanded/runs/depth include candidates.json for reranking, depth.csv with one row per question and cutoff, and summary.json. Keep this cache tied to the frozen B1 index. See D1 in EXPERIMENTS.md for the overlap definition.

## Reranking

Run these after the development baseline, in this order, because later steps reuse earlier results. Results are in [EXPERIMENTS.md](EXPERIMENTS.md). The BGE model is about 588 MB and runs locally. The Cohere steps send questions and policy excerpts to Cohere, and judging sends them to DeepSeek, both through OpenRouter. These calls are metered.

```bash
# R0, R1: local BGE
uv pip install -r evals/deepeval/requirements-rerank.txt
python evals/deepeval/download_bge.py
python evals/deepeval/time_search.py
python evals/deepeval/rerank_bge.py
python evals/deepeval/score_rerank.py
# C0, C1: Cohere on the same candidates
python evals/deepeval/rerank_cohere.py
python evals/deepeval/score_rerank.py --reranker cohere
# C2: 20 candidates
python evals/deepeval/search_k20.py
python evals/deepeval/rerank_cohere.py --candidates 20
python evals/deepeval/score_rerank.py --reranker cohere20
# C3: known plan only
python evals/deepeval/search_k20.py --product-filter
python evals/deepeval/rerank_cohere.py --product-filter
python evals/deepeval/score_rerank.py --reranker cohere20_product
# H1: add keyword search
python evals/deepeval/search_hybrid.py
python evals/deepeval/rerank_cohere.py --hybrid
python evals/deepeval/score_rerank.py --reranker hybrid
# H2: remove the plan name from the reranker query
python evals/deepeval/rerank_cohere.py --strip-plan
python evals/deepeval/score_rerank.py --reranker stripped
# H3: keep five passages
python evals/deepeval/keep_k.py --k 5
```

`report_rerank.py --reranker NAME` prints the comparison for any of these runs.

## Held-out test and parent-child chunking

`final_exam.py` compares the original search with H1 on the 80 held-out questions. `parent_child.py` builds a separate index and never changes the app's index. Its `--split test` run needs the held-out results first. Both setups have now been scored on these 80 questions, so do not tune on them.

```bash
python evals/deepeval/final_exam.py --split test
python evals/deepeval/parent_child.py --build --search --score
python evals/deepeval/parent_child.py --split test --build --search --score
```

## Generator alone

`generator.py` tests the answer-writing step without retrieval. Every search returns passages chosen by the test: `right` uses the reference passages and `wrong` uses another topic from the same plan. DeepSeek V4.1 Flash writes and judges through OpenRouter.

```bash
python evals/deepeval/generator.py --evidence right
python evals/deepeval/generator.py --evidence wrong
```

`generator_scores.py --prompt before|after` runs the 80 held-out questions, and `--report` combines all 200 using only DeepEval scores.

`rag_triad.py --search original|improved` runs the RAG triad on all 200 saved retrievals, and `--report` compares them.

`app_check.py` runs the real agent on all 200 questions without supplying the plan. Use a new `--name` to test a changed agent, because saved answers are reused.
