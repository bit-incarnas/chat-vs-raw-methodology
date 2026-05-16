# Chat-mode probes

Three small Python probes that hit `/v1/chat/completions` with standard benchmark prompts and score the responses with the same scorers used by `lm-eval-harness` (where possible).

| File | Lines | Purpose |
| :--- | --: | :--- |
| `bench_chat_ifeval.py` | 264 | ifeval via chat-completions; imports lm-eval's `instructions_registry` scorer |
| `bench_chat_math.py` | 427 | gsm8k + MATH-500 via chat-completions; LaTeX-aware MATH-500 scoring with sympy |
| `bench_chat_humaneval.py` | 328 | HumanEval via chat-completions; subprocess-sandboxed test execution |

## Provenance

These are point-in-time copies of the operator's bench probe tools as they existed on 2026-05-15 PDT, the day the chat-vs-raw gap was investigated and these probes were built.

The probes are self-contained — they don't require any upstream pipeline to run. The copies here are pinned to the runs that produced the numbers in `../results/`. If you fork or adapt them, they should keep working indefinitely against any OpenAI-compatible chat endpoint.

## Common interface

All three probes take the same positional arguments and roughly the same flags:

```
python <probe>.py <endpoint_url> <label> [--limit N] [--no-thinking] [--max-tokens N]
```

- `endpoint_url`: full URL to the server, e.g. `http://localhost:11436`. The probe appends `/v1/chat/completions`.
- `label`: a name for the run. Output files will be named `<label>.json`, `<label>.samples.jsonl`, `<label>.md`.
- `--limit N`: number of prompts to evaluate. Defaults vary per probe.
- `--no-thinking`: sets `chat_template_kwargs.enable_thinking=false` in the request body. Drop the flag to enable thinking.
- `--max-tokens N`: per-request output token limit. Defaults to 4096.

## Output files

Each run writes three files alongside the probe (or wherever your script's CWD is):

- `<label>.json` — aggregate results, frontmatter-style. Score breakdowns, mean elapsed time, mean completion tokens.
- `<label>.samples.jsonl` — one JSON object per prompt: the prompt, the response, the scoring detail, elapsed time, completion token count, budget-hit flag.
- `<label>.md` — human-readable summary table.

The `.samples.jsonl` file is the load-bearing one if you want to inspect why specific prompts failed. It includes the full model response, the constraint set, and the per-constraint pass/fail.

## Dependencies

- Python 3.10+
- `lm_eval` (for `instructions_registry` import in the ifeval probe)
- `datasets` (for loading `google/IFEval`, `gsm8k`, `HuggingFaceH4/MATH-500`, `openai_humaneval`)
- `sympy` + `antlr4-python3-runtime` (only for `bench_chat_math.py` MATH-500 scoring)

```
pip install lm_eval datasets sympy antlr4-python3-runtime
```

No torch. No transformers. The probes use `urllib.request` from stdlib — they don't hold any model in memory, they just hit a network endpoint.

## License

The probes are MIT-licensed (matches the operator's other public-facing tooling). If you adapt them, attribution is appreciated but not required.
