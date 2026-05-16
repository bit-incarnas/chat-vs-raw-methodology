#!/usr/bin/env python3
"""bench_chat_ifeval.py — ifeval via /v1/chat/completions, reusing lm-eval's
checker logic but routing through chat-mode + thinking-aware.

Sibling to bench_chat_math.py. Same pattern, different scorer.

Built 2026-05-15 to investigate whether the May 13 ifeval 27.5%/29% prompt-strict
score was suppressed by lm-eval's raw-completions methodology (as gsm8k 35%
→ 97% under chat-completions showed). Uses the IDENTICAL constraint-check
logic that lm-eval-harness uses, just driven through chat-completions
instead of raw /v1/completions.

Reports prompt-level + instruction-level acc in both strict and loose modes
(matches AA's IFBench-adjacent methodology).

Usage:
    tools/bench_chat_ifeval.py <endpoint_url> <label> [--limit N] [--no-thinking]
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

# Lazy-imported only when needed to avoid the lm-eval venv hit on --help
def _load_scorer():
    from lm_eval.tasks.ifeval.utils import (  # noqa: E402
        InputExample,
        test_instruction_following_strict,
        test_instruction_following_loose,
    )
    return InputExample, test_instruction_following_strict, test_instruction_following_loose


def load_ifeval(limit: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("google/IFEval", split="train")
    return [dict(ds[i]) for i in range(min(limit, len(ds)))]


def call_chat(endpoint: str, prompt: str, model: str, thinking: bool,
              max_tokens: int, temperature: float = 0.0, timeout: int = 600) -> dict:
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if model:
        body["model"] = model
    req = Request(
        f"{endpoint}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
        elapsed = time.time() - t0
        msg = (data.get("choices") or [{}])[0].get("message", {}) or {}
        usage = data.get("usage") or {}
        return {
            "content": msg.get("content") or "",
            "reasoning_content": msg.get("reasoning_content") or "",
            "elapsed": elapsed,
            "completion_tokens": usage.get("completion_tokens", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "error": None,
        }
    except (HTTPError, URLError) as e:
        return {"content": "", "reasoning_content": "", "elapsed": time.time() - t0,
                "completion_tokens": 0, "prompt_tokens": 0, "error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("endpoint")
    ap.add_argument("label")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--model", default="")
    args = ap.parse_args()

    endpoint = args.endpoint.rstrip("/")
    thinking = not args.no_thinking
    label = args.label

    out_dir = Path("/media/ai/reports/chat-ifeval")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{label}.json"
    md_path = out_dir / f"{label}.md"
    samples_path = out_dir / f"{label}.samples.jsonl"

    print(f"[bench_chat_ifeval] endpoint:  {endpoint}/v1/chat/completions")
    print(f"[bench_chat_ifeval] label:     {label}")
    print(f"[bench_chat_ifeval] thinking:  {thinking}")
    print(f"[bench_chat_ifeval] limit:     {args.limit}")
    print(f"[bench_chat_ifeval] max_tok:   {args.max_tokens}")
    print()

    print("[bench_chat_ifeval] loading IFEval + scorer...")
    examples = load_ifeval(args.limit)
    InputExample, test_strict, test_loose = _load_scorer()
    print(f"[bench_chat_ifeval] loaded:    {len(examples)} prompts")
    print()

    # Per-prompt aggregates
    n_total = 0
    n_prompt_strict = 0
    n_prompt_loose = 0
    n_inst_strict = 0
    n_inst_strict_total = 0
    n_inst_loose = 0
    n_inst_loose_total = 0
    n_budget_hit = 0
    n_errors = 0
    total_elapsed = 0.0
    total_completion_tokens = 0
    total_reasoning_chars = 0

    t_start = time.time()
    samples_f = samples_path.open("w")

    for i, ex in enumerate(examples):
        r = call_chat(endpoint, ex["prompt"], args.model, thinking, args.max_tokens)
        content = r["content"]
        # If thinking-on truncated mid-reasoning, content may be empty; use
        # reasoning_content as a fallback for scoring (lm-eval's strict mode
        # is regex-based so it tolerates this — loose mode reformats)
        scoring_text = content if content.strip() else r["reasoning_content"]
        budget_hit = r["completion_tokens"] >= args.max_tokens - 10 and not content.strip()

        if r["error"]:
            n_errors += 1
            ps = pl = False
            inst_strict_pf = inst_loose_pf = [False] * len(ex["instruction_id_list"])
        else:
            inp = InputExample(
                key=ex["key"], instruction_id_list=ex["instruction_id_list"],
                prompt=ex["prompt"], kwargs=ex["kwargs"],
            )
            try:
                out_strict = test_strict(inp, scoring_text)
                ps = out_strict.follow_all_instructions
                inst_strict_pf = out_strict.follow_instruction_list
            except Exception as e:
                ps = False
                inst_strict_pf = [False] * len(ex["instruction_id_list"])
            try:
                out_loose = test_loose(inp, scoring_text)
                pl = out_loose.follow_all_instructions
                inst_loose_pf = out_loose.follow_instruction_list
            except Exception:
                pl = False
                inst_loose_pf = [False] * len(ex["instruction_id_list"])

        n_total += 1
        if ps:
            n_prompt_strict += 1
        if pl:
            n_prompt_loose += 1
        n_inst_strict += sum(1 for v in inst_strict_pf if v)
        n_inst_strict_total += len(inst_strict_pf)
        n_inst_loose += sum(1 for v in inst_loose_pf if v)
        n_inst_loose_total += len(inst_loose_pf)
        total_elapsed += r["elapsed"]
        total_completion_tokens += r["completion_tokens"]
        total_reasoning_chars += len(r["reasoning_content"])
        if budget_hit:
            n_budget_hit += 1

        json.dump({
            "i": i,
            "key": ex["key"],
            "prompt": ex["prompt"],
            "instructions": ex["instruction_id_list"],
            "prompt_strict": ps,
            "prompt_loose": pl,
            "inst_strict": inst_strict_pf,
            "inst_loose": inst_loose_pf,
            "elapsed": r["elapsed"],
            "completion_tokens": r["completion_tokens"],
            "reasoning_chars": len(r["reasoning_content"]),
            "budget_hit": budget_hit,
            "content": content[:5000],
            "reasoning_content": r["reasoning_content"][:2000],
            "error": r["error"],
        }, samples_f)
        samples_f.write("\n")
        samples_f.flush()

        ps_m = "✓" if ps else " "
        pl_m = "✓" if pl else " "
        bh_m = " B" if budget_hit else "  "
        n_inst = len(ex["instruction_id_list"])
        s_pass = sum(1 for v in inst_strict_pf if v)
        print(f"  [{i+1:3}/{len(examples)}] strict {ps_m} loose {pl_m}{bh_m}  "
              f"inst {s_pass}/{n_inst}  {r['elapsed']:5.1f}s  {r['completion_tokens']:>5}tok")

    samples_f.close()
    t_end = time.time()

    p_strict = n_prompt_strict / n_total if n_total else 0
    p_loose = n_prompt_loose / n_total if n_total else 0
    i_strict = n_inst_strict / n_inst_strict_total if n_inst_strict_total else 0
    i_loose = n_inst_loose / n_inst_loose_total if n_inst_loose_total else 0

    summary = {
        "label": label,
        "endpoint": endpoint,
        "thinking_enabled": thinking,
        "task": "ifeval",
        "n_total": n_total,
        "prompt_strict_acc": p_strict,
        "prompt_loose_acc": p_loose,
        "inst_strict_acc": i_strict,
        "inst_loose_acc": i_loose,
        "n_budget_hit": n_budget_hit,
        "n_errors": n_errors,
        "mean_elapsed_per_q": total_elapsed / n_total if n_total else 0,
        "mean_completion_tokens": total_completion_tokens / n_total if n_total else 0,
        "mean_reasoning_chars": total_reasoning_chars / n_total if n_total else 0,
        "wall_seconds": t_end - t_start,
        "samples_path": str(samples_path),
    }
    json.dump(summary, json_path.open("w"), indent=2)

    with md_path.open("w") as f:
        f.write(f"# bench_chat_ifeval — {label}\n\n")
        f.write(f"- **Endpoint**: `{endpoint}/v1/chat/completions`\n")
        f.write(f"- **Thinking**: `{thinking}`\n")
        f.write(f"- **Task**: ifeval, n={n_total}\n")
        f.write(f"- **Prompt-level strict**: **{p_strict:.1%}** ({n_prompt_strict}/{n_total})\n")
        f.write(f"- **Prompt-level loose**:  **{p_loose:.1%}** ({n_prompt_loose}/{n_total})\n")
        f.write(f"- **Inst-level strict**:   **{i_strict:.1%}** ({n_inst_strict}/{n_inst_strict_total})\n")
        f.write(f"- **Inst-level loose**:    **{i_loose:.1%}** ({n_inst_loose}/{n_inst_loose_total})\n")
        f.write(f"- **Budget-cap hits**: {n_budget_hit}\n")
        f.write(f"- **Errors**: {n_errors}\n")
        f.write(f"- **Mean wall/Q**: {summary['mean_elapsed_per_q']:.1f}s\n")
        f.write(f"- **Total wall**: {summary['wall_seconds']:.0f}s ({summary['wall_seconds']/60:.1f}m)\n")
        f.write(f"- **Samples**: `{samples_path}`\n")

    print()
    print("============================================================")
    print(f"[bench_chat_ifeval] prompt-level strict: {p_strict:.1%} ({n_prompt_strict}/{n_total})")
    print(f"[bench_chat_ifeval] prompt-level loose:  {p_loose:.1%} ({n_prompt_loose}/{n_total})")
    print(f"[bench_chat_ifeval] inst-level strict:   {i_strict:.1%} ({n_inst_strict}/{n_inst_strict_total})")
    print(f"[bench_chat_ifeval] inst-level loose:    {i_loose:.1%} ({n_inst_loose}/{n_inst_loose_total})")
    print(f"[bench_chat_ifeval] budget-cap hits:     {n_budget_hit}")
    print(f"[bench_chat_ifeval] errors:              {n_errors}")
    print(f"[bench_chat_ifeval] wall:                {summary['wall_seconds']:.0f}s ({summary['wall_seconds']/60:.1f}m)")
    print(f"[bench_chat_ifeval] outputs:             {json_path}")
    print("============================================================")

    sys.exit(0 if n_errors == 0 else 1)


if __name__ == "__main__":
    main()
