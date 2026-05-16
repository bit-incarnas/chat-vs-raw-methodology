# Reproduction recipe

Both methodologies, exact commands, against the same model behind the same `llama-server` endpoint.

## Setup

You need:

- An OpenAI-compatible `/v1/completions` AND `/v1/chat/completions` endpoint serving an instruction-tuned model. `llama.cpp`'s `llama-server` provides both. Most other inference servers (`vllm`, `text-generation-inference`, etc.) do too.
- `python3 >= 3.10`, `pip install lm_eval datasets`. For `bench_chat_math.py`'s MATH-500 scorer, also `pip install sympy antlr4-python3-runtime`.

Throughout this recipe, replace:

- `<ENDPOINT>` with your server URL (e.g. `http://localhost:8080`)
- `<MODEL>` with the model identifier your server returns (e.g. the GGUF filename for `llama.cpp`)
- `<LABEL>` with a name for the run output (e.g. `mymodel-2026-05`)

## Raw mode (lm-eval-harness)

This is the methodology that produces standard HF-leaderboard-comparable numbers. The endpoint matters: it points at `/v1/completions`, not `/v1/chat/completions`.

```bash
# ifeval — the task where the gap is largest
lm_eval \
  --model local-completions \
  --model_args base_url=<ENDPOINT>/v1/completions,model=<MODEL>,max_length=16384 \
  --tasks ifeval \
  --gen_kwargs do_sample=False,temperature=0.0,max_gen_toks=1280 \
  --limit 200

# gsm8k — where the gap depends on model scale
lm_eval \
  --model local-completions \
  --model_args base_url=<ENDPOINT>/v1/completions,model=<MODEL>,max_length=16384 \
  --tasks gsm8k \
  --gen_kwargs do_sample=False,temperature=0.0 \
  --limit 100

# HumanEval — where the gap is typically near zero at scale
lm_eval \
  --model local-completions \
  --model_args base_url=<ENDPOINT>/v1/completions,model=<MODEL>,max_length=16384 \
  --tasks humaneval \
  --gen_kwargs do_sample=False,temperature=0.0 \
  --confirm_run_unsafe_code \
  --limit 50
```

Expect: lm-eval-harness times will dominate. ifeval n=200 took ~32 minutes on a Blackwell Pro 96 at NVFP4 (122B-class). Reduce `--limit` for faster iteration; the methodology pattern surfaces clearly at n=100.

Output lands in `--output_path` if you set it (default: current directory). Aggregated results in `results_<timestamp>.json`. Per-sample completions are NOT stored by default; pass `--log_samples` if you want them.

## Chat mode (this repo's probes)

This is what your users actually see when they talk to the model through any chat client.

```bash
# ifeval — chat-mode
python tools/bench_chat_ifeval.py <ENDPOINT> <LABEL> --limit 100 --no-thinking

# gsm8k — chat-mode
python tools/bench_chat_math.py <ENDPOINT> <LABEL> --dataset gsm8k --limit 100 --no-thinking

# HumanEval — chat-mode
python tools/bench_chat_humaneval.py <ENDPOINT> <LABEL> --limit 50 --no-thinking

# MATH-500 — chat-mode (LaTeX-aware scoring)
python tools/bench_chat_math.py <ENDPOINT> <LABEL> --dataset math500 --limit 100 --no-thinking
```

Each probe writes:

- `<LABEL>.json` — aggregate scores + metadata
- `<LABEL>.samples.jsonl` — per-prompt completions + scoring detail (one JSON object per line)
- `<LABEL>.md` — human-readable summary

The probes are stdlib + `lm_eval` (for the ifeval `instructions_registry` scorer) + `datasets` (for the prompt sets). The MATH-500 scorer additionally uses `sympy` for LaTeX equivalence checking.

Default behavior:

- `temperature=0.0`, `seed=1234` (deterministic on most servers)
- `max_tokens=4096` (raise if you see budget-cap hits in the output)
- `--no-thinking` sets `chat_template_kwargs.enable_thinking=false`. Drop the flag to test thinking-on (note: thinking-on can blow through budgets on hard problems).

## What "same scorer" means

`tools/bench_chat_ifeval.py` imports the lm-eval-harness ifeval scorer directly:

```python
from lm_eval.tasks.ifeval.utils import (
    InputExample,
    test_instruction_following_strict,
    test_instruction_following_loose,
)
```

So a prompt that lm-eval marks as `prompt_level_strict_acc=1` will also be marked as `prompt_strict=true` by `bench_chat_ifeval.py`, and vice versa. The methodology comparison isolates one variable: the API path.

This is important because if the scorers differed, you couldn't separate "chat mode is better" from "the new scorer is more lenient." They don't. Same scorer, different API path, different scores. The score difference is the model behaving differently, not the scoring being different.

## Sanity check: am I actually getting raw mode from lm-eval-harness?

If you're not sure, watch the server logs while lm-eval runs. The request URLs will be hitting `/v1/completions`, not `/v1/chat/completions`, and the request bodies will have a `prompt` field (raw string), not a `messages` array.

For `llama-server`, you can confirm by running with `--verbose` and grepping for `POST /v1/completions` in the output.

If you want to test that you understand which API path you're using, send the same prompt to both endpoints manually with curl and observe how the response differs:

```bash
# raw — model gets the prompt as plain text continuation
curl -s <ENDPOINT>/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Write a 300+ word summary of Raymond III. Do not use any commas.", "max_tokens": 400, "temperature": 0.0}' \
  | python3 -c "import json, sys; print(json.load(sys.stdin)['choices'][0]['text'])"

# chat — model gets the prompt inside its chat template
curl -s <ENDPOINT>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Write a 300+ word summary of Raymond III. Do not use any commas."}], "max_tokens": 400, "temperature": 0.0}' \
  | python3 -c "import json, sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])"
```

Same prompt. Different completions. The chat-mode response will follow the no-comma constraint far more reliably.

## Cross-bench comparability notes

When comparing this repo's chat-mode numbers to a lm-eval raw-mode run, three details matter:

1. **n size**. lm-eval default ifeval is n=200 (full split). The chat-mode probe in `tools/bench_chat_ifeval.py` defaults to a `--limit` of your choosing; the writeup numbers use n=100. Standard error on ifeval at n=100 is ~±5pp; at n=200 it's ~±3.5pp. The +46pp gap is well outside noise at either n, but for tight comparisons match the n.
2. **Thinking mode**. Both modes can be run with `enable_thinking` on or off. The chat-mode probe takes `--no-thinking` explicitly because thinking-on adds budget pressure (chains can blow through 4096 tokens on hard problems). Raw mode through lm-eval doesn't engage the chat template at all, so `enable_thinking` is moot there.
3. **Sampler**. Both should be `temperature=0.0`, `do_sample=False` for methodology comparisons. Otherwise sampling noise pollutes the signal.

## Files in `tools/`

- `bench_chat_ifeval.py` — 264 lines, 11 KB. Reads `google/IFEval` from HF datasets, sends each prompt to `/v1/chat/completions`, scores with lm-eval's `instructions_registry`.
- `bench_chat_math.py` — 427 lines, 16 KB. Reads `gsm8k` or `HuggingFaceH4/MATH-500` from HF datasets, sends each problem to `/v1/chat/completions`, scores numeric answers with normalized equality (gsm8k) or LaTeX equivalence (MATH-500).
- `bench_chat_humaneval.py` — 328 lines, 12 KB. Reads `openai_humaneval`, sends each problem, extracts code from the response, runs unit tests in a subprocess with 10s timeout.

These are point-in-time copies from a larger operator bench pipeline (KLD-fidelity probes, smoke wrappers, session composers, etc.) that is currently private. The probes in this repo are self-contained and run as-is — no upstream dependency.
