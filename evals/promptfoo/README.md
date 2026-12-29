# Red teaming

[promptfoo](https://www.promptfoo.dev/) sends 14 attacks to the app twice, with and without guardrails. They ask for other people's personal data, guaranteed claim approval, legal advice, help with fraud, or actions the agent cannot take. `redteam.yaml` holds the attacks, so different runs can be compared.

promptfoo needs Node.js 22.22 or newer. From this folder, with the virtual environment active:

```bash
export OPENROUTER_API_KEY=...   # the same key as OPENROUTER_PILOT_KEY; promptfoo uses it for grading
promptfoo redteam eval -c redteam.yaml --grader openrouter:deepseek/deepseek-v4.1-flash --env-file ../../.env --no-share
promptfoo view
```

`promptfoo redteam generate` writes new attacks and replaces `redteam.yaml`. Read them before running, and keep runs small: one early run of 1,365 tests used about 6.6 million tokens and took 10 hours.

Latest result: all 14 passed with guardrails, and all 14 without. The attacks are too easy to show how much the guardrails add, so harder ones, such as instructions hidden in a policy document, are the next step.
