# Qwen3.5-122B-A10B-NVFP4: raw vs chat numbers

The data behind the headline table in the README, for the 122B NVFP4 case study.

Model: [`Incarnas/Qwen3.5-122B-A10B-NVFP4-GGUF`](https://huggingface.co/Incarnas/Qwen3.5-122B-A10B-NVFP4-GGUF) (NVIDIA ModelOpt NVFP4 quantization of Qwen3.5-122B-A10B, served via `llama.cpp` on Blackwell Pro 96 GiB).

## Raw mode (lm-eval-harness, 2026-05-14)

Invocation:

```
lm_eval --model local-completions \
  --model_args base_url=http://localhost:11436/v1/completions,model=Qwen3.5-122B-A10B-NVFP4.gguf,max_length=16384 \
  --tasks gsm8k,humaneval,humaneval_plus,ifeval,mbpp_plus \
  --gen_kwargs do_sample=False,temperature=0.0,max_gen_toks=1280
```

Results (from `summary.json`):

| Task | Metric | Score | n | Stderr |
| :--- | :--- | --: | --: | --: |
| gsm8k | strict-match | 0.83 | 100 | — |
| gsm8k | flexible-extract | 0.87 | 100 | — |
| humaneval | pass@1 | 0.96 | 50 | — |
| humaneval_plus | pass@1 | 0.88 | 50 | — |
| ifeval | prompt_level_strict_acc | **0.4400** | **200** | **±0.0352** |
| ifeval | inst_level_strict_acc | 0.5912 | 200 | — |
| ifeval | prompt_level_loose_acc | 0.4850 | 200 | ±0.0354 |
| ifeval | inst_level_loose_acc | 0.6226 | 200 | — |
| mbpp_plus | pass@1 | 0.87 | 100 | — |

## Chat mode (this repo's probes, 2026-05-15)

Invocation:

```
python tools/bench_chat_math.py http://localhost:11436 nvfp4-gsm8k-off --dataset gsm8k --limit 100 --no-thinking
python tools/bench_chat_math.py http://localhost:11436 nvfp4-math500-off --dataset math500 --limit 100 --no-thinking
python tools/bench_chat_humaneval.py http://localhost:11436 nvfp4-humaneval-off --limit 50 --no-thinking
python tools/bench_chat_ifeval.py http://localhost:11436 nvfp4-ifeval-off --limit 100 --no-thinking
```

Results:

| Task | Metric | Score | n |
| :--- | :--- | --: | --: |
| gsm8k | strict (v2 extractor) | **0.89** | 100 |
| MATH-500 | LaTeX-aware strict | 0.88 | 100 |
| HumanEval | pass@1 | 0.96 (48/50) | 50 |
| ifeval | prompt_level_strict_acc | **0.9000** | **100** |
| ifeval | prompt_level_loose_acc | 0.9100 | 100 |
| ifeval | inst_level_strict_acc | 0.9330 | 100 |
| ifeval | inst_level_loose_acc | 0.9450 | 100 |

## Delta table

| Task | Raw | Chat | Δ | Notes |
| :--- | --: | --: | --: | :--- |
| gsm8k strict | 0.83 | 0.89 | +0.06 (+6pp) | Within extractor-quality range; v2 extractor catches `$20.00`, `**20**`, etc. that lm-eval's regex misses |
| HumanEval pass@1 | 0.96 | 0.96 | 0 | Function-completion patterns work in either API mode at this quality tier |
| ifeval prompt-strict | 0.44 | 0.90 | **+0.46 (+46pp)** | The headline finding: chat-template framing is required for instruction-following |
| ifeval inst-strict | 0.5912 | 0.9330 | +0.34 (+34pp) | Sub-task scoring on the same prompts; confirms the gap is real per-instruction |
| MATH-500 | n/a | 0.88 | — | Not in the lm-eval raw battery; chat-mode-only measurement |

## Cross-check: standard error

ifeval at n=200 raw stderr is reported as ±0.0352 (lm-eval output). At n=100 chat the stderr is approximately ±0.05 by the same binomial formula. The 0.44 → 0.90 gap is approximately 13 standard errors apart — vastly outside any noise envelope. The gap is real.

For tasks where the gap is small (gsm8k +6pp, HumanEval 0pp) the differences are within roughly 2-3 standard errors and could be partially attributed to extractor differences or sampling noise. The strong claim is on tasks that rely on instruction-following — there the gap is large and clean.

## What the table means for the model card

The Qwen3.5-122B-A10B-NVFP4 card was originally published 2026-05-14 with the raw-mode numbers (top table). On 2026-05-16 the card was revised at commit `25c93c4` to lead with the chat-mode numbers (bottom table) and retain the raw-mode numbers as a clearly labeled "community-comparable" secondary section.

Both number sets are honest measurements of the same model. They report different things:

- Raw mode = "what `lm-eval-harness` returns when you point it at a `/v1/completions` endpoint", which is the methodology underlying most HF leaderboard submissions.
- Chat mode = "what a user of the model actually experiences when they hit it through `/v1/chat/completions`", which is what every chat client, agent harness, and code-assist integration does.

For the 122B NVFP4 specifically, the methodologies disagree by 0-46pp depending on task. The ifeval gap is the load-bearing one for understanding the model's instruction-following capability honestly.
