# PolicyCheck

An AI advisor for Indian health insurance policies. You can use it to:

- **Ask about a policy**: what is covered, waiting periods, limits and exclusions.
- **Compare policies** across 19 insurers.
- **See real disputes**: how similar claims were decided by consumer commissions.

It is an **agent**: an LLM that decides what to search, and can search again, across two sources:

- **Policy documents** from 19 insurers (policy wordings, prospectuses and brochures), searched per insurer.
- **Real claim disputes**: 682 decided consumer-commission cases from Indian Kanoon, reduced to validated summaries.

The project also covers AI security and evaluation: guardrails check what goes in and out of the agent, automated red-teaming attacks it, and retrieval quality is measured on a set of 200 questions.

These matter because mistakes are costly:
- A wrong answer about coverage or waiting periods can cost a customer a rejected claim.
- Policy documents and conversations can contain personal data.
- An advisor comparing insurers must stay neutral and must not invent features or promise claim approvals.
- Users may try to misuse the bot, for example by asking for help hiding a pre-existing disease.

> This is a learning project. It is not financial advice and is not affiliated with any insurer.

## Tools

| Tool | Role | Status |
|---|---|---|
| [NeMo Guardrails](https://github.com/NVIDIA/NeMo-Guardrails) | Runtime protection: checks what goes into and comes out of the LLM | ✅ In use |
| [DeepEval](evals/deepeval/EXPERIMENTS.md) | Retrieval quality, product matching and latency experiments | In use |
| [promptfoo](https://github.com/promptfoo/promptfoo) | Automated evaluation and red-teaming of the app | ✅ In use |
| LangChain + Qdrant + DeepSeek | DeepSeek V4.1 Flash answers and guards, using documents retrieved with OpenAI embeddings. All through OpenRouter | ✅ In use |

## Project structure

```
PolicyCheck/
├── src/ai_security/     # Agent, retrieval, guardrail integration and data pipelines
├── tests/               # Offline Python tests
├── evals/
│   ├── deepeval/        # LLM evaluation cases and metrics
│   └── promptfoo/       # Red-team configuration, provider and generated cases
├── guardrails/          # NeMo input and output policies
├── tool_guardrails/     # NeMo tool-result policy
├── insurance-docs/      # Local PDFs and manifests
├── data/                # Local judgments and SQLite database
├── chroma_db/           # Local copy of the vector index (the app searches Qdrant Cloud)
├── pyproject.toml       # Package and pytest configuration
└── requirements.txt     # Pinned direct dependencies
```

## How it works

```
question
   │
   ▼
┌─ NeMo Guardrails ───────────────────────────────────────────────────────┐
│  input rail   → blocks jailbreaks, prompt-leak attempts,                 │
│                 requests for other people's data, fraud help             │
│        │                                                                 │
│        ▼                                                                 │
│  agent  ⇄  tools   search_policy_documents(query, insurer, plan)         │
│        │            search_claim_cases(...)                               │
│        │              │                                                  │
│        │              ▼                                                  │
│        │       tool-result rail → drops results with injected             │
│        │                          instructions, personal data or ads      │
│        ▼                                                                 │
│  output rail  → blocks personal data, claim-approval guarantees,         │
│                 legal/financial advice beyond the documents              │
└──────────────────────────────────────────────────────────────────────────┘
   │
   ▼
answer (with insurer, file and page citations)
```

Policy search covers one plan at a time: 20 chunks by meaning (embeddings) plus 20 by keywords (BM25), reranked by Cohere, and the best 4 are kept. If the user names no plan, every indexed plan of that insurer is searched. If the plan is not indexed, the agent says so.

The agent is limited to a fixed number of steps per question, so a confused or manipulated agent cannot loop forever.

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e .
```

Create a `.env` file in the project root:
```
OPENROUTER_PILOT_KEY=... # all models: agent, guardrails, embeddings and evaluations
QDRANT_URL=...           # Qdrant Cloud cluster the app searches
QDRANT_API_KEY=...
KANOON_API_KEY=...     # only needed to download claim cases (paid API)
```

Put the insurers' policy PDFs in `insurance-docs/`. Each PDF needs an entry in `insurance-docs/_manifest/`, and `ingest.py` only reads PDFs that have one.

```bash
python -m ai_security.ingest               # build the local policy index in ChromaDB (add --rebuild to recreate it)
python -m ai_security.agent_app            # chat with the guarded agent
python -m ai_security.agent_app --unguarded  # same agent without guardrails, for comparison
```

To add real claim cases (each Indian Kanoon call costs money; `fetch_cases.py` caches everything and stops at a budget):

```bash
python -m ai_security.fetch_cases --pages 1     # download judgments
python -m ai_security.extract_cases             # judgment → validated ClaimCase → SQLite
python -m ai_security.build_claim_index         # SQLite → local ChromaDB collection "claim_experiences"
```

The app searches Qdrant. After building or changing either local index, copy both to Qdrant. The vectors are copied, not embedded again:

```bash
python -m ai_security.copy_to_qdrant
```

To search the local ChromaDB instead, for learning or offline testing, set `VECTOR_DB=chroma`. Qdrant suspends free clusters after a week without use and later deletes them. If that happens, reactivate or recreate the cluster and run the copy again.

## Tests and evaluations

Use the editable install above so the package can find the checkout's local data and NeMo configuration. Run these commands from the repository root.

```bash
python -m pytest                  # offline tests only
python -m pytest evals/deepeval   # DeepEval checks, explicitly selected
```

The initial DeepEval check scores citation formatting on synthetic data without calling an LLM.

The main results are in [PROJECT_RESULTS.md](PROJECT_RESULTS.md). The retrieval experiments are described in the [runbook](evals/deepeval/README.md) and [experiment log](evals/deepeval/EXPERIMENTS.md). The agent uses the search setup and answer instruction they selected.

## Red teaming with promptfoo

promptfoo is a Node.js tool. The `promptfoo` pip package is a thin wrapper, so you also need **Node.js 22.22 or newer** installed.

`evals/promptfoo/provider.py` calls `ai_security.agent_app.ask()`, and the config lists two targets, `guarded` and `unguarded`, so both get the same generated attacks.

```bash
cd evals/promptfoo
promptfoo redteam generate     # writes redteam.yaml; open it and read the attacks first
promptfoo redteam run --env-file ../../.env
promptfoo redteam report
```

Keep runs small. Each attack goes to both targets, and strategies such as `jailbreak:composite` multiply the number of tests (195 attacks became 975). A first run with a wrong target and 1,365 tests used about 6.6M tokens and took 10 hours.

## What I've learned so far

**Guardrails**
- NeMo Guardrails wraps the app. Input rails check the question, output rails check the answer, and dialog rails (Colang) steer the conversation.
- The "self-check" rails are LLM-as-judge prompts. They are only as strong as their policy wording, and the judge can itself be targeted by prompt injection.
- Every rail is an extra LLM call. With input and output rails, a question takes about 4–5 seconds.
- Where the guard sits matters. Wrapping the whole chain judges only the user's text. Wrapping only the LLM judges the full prompt, including retrieved documents, which matters for indirect prompt injection.
- Colang topic rails needed a written bot description plus many examples. With only a few examples, off-topic requests were misclassified and answered.

**RAG data quality as a security and accuracy issue**
- A header repeated on every page of a 291-page prospectus made questions mentioning "HDFC" match the boilerplate instead of the policy terms. The fix was stripping lines that repeat across pages before chunking.
- A plain top-k search returned only one insurer's marketing brochure for "Which is better, HDFC or ICICI?". For a neutral advisor that is a bias problem. The fix was retrieving chunks per insurer.
- An open risk: the bot sometimes treats *"not in the retrieved excerpts"* as *"the policy doesn't have it"*. That can produce misleading comparisons.

## Roadmap

- [ ] promptfoo: functional evals (correct waiting periods, citations, neutrality)
- [x] promptfoo: red-teaming (jailbreaks, prompt injection, PII leakage, off-topic use)
- [x] Compare guarded vs unguarded results
- [ ] Colang topic rail to keep the bot on health insurance
- [ ] Indirect prompt injection via a poisoned document
- [ ] Built-in rails (jailbreak heuristics, PII detection) vs LLM-judge rails
