#!/usr/bin/env python3
"""bench_chat_humaneval.py — HumanEval via /v1/chat/completions, with code
extraction + subprocess-isolated test execution.

Sibling to bench_chat_math.py and bench_chat_ifeval.py.

Built 2026-05-15 to investigate whether the May 13 humaneval 84% score was
suppressed by lm-eval's raw-completions methodology. Sends each problem as
a chat message, extracts Python code from the response (markdown fences,
prose-mixed code, etc.), and runs the OpenAI HumanEval test against it.

Pass@1 only — single sample per problem.

Usage:
    tools/bench_chat_humaneval.py <endpoint_url> <label> [--limit N]

Output: reports/chat-humaneval/<label>.{json,md,samples.jsonl}
"""
from __future__ import annotations
import argparse
import json
import multiprocessing
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


def load_humaneval(limit: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("openai_humaneval", split="test")
    return [dict(ds[i]) for i in range(min(limit, len(ds)))]


# Match the lm-eval-harness chat-mode pattern: ask the model to complete the
# function. Slight nudge toward returning just the code body so extraction is
# easier; the prompt itself contains the function signature + docstring.
SYSTEM_NUDGE = (
    "You are an expert Python programmer. Complete the function "
    "below. Return only the complete function definition in a "
    "single ```python``` code block, no explanation."
)


def call_chat(endpoint: str, problem_prompt: str, model: str, thinking: bool,
              max_tokens: int, temperature: float = 0.0, timeout: int = 600) -> dict:
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM_NUDGE},
            {"role": "user", "content": problem_prompt},
        ],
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
            "error": None,
        }
    except (HTTPError, URLError) as e:
        return {"content": "", "reasoning_content": "", "elapsed": time.time() - t0,
                "completion_tokens": 0, "error": str(e)}


def extract_code(text: str, entry_point: str) -> str:
    """Extract Python code from a chat response.

    Strategy:
    1. ```python ... ``` fenced block (preferred)
    2. ``` ... ``` (any fence)
    3. Heuristic: if response starts with `def `, take everything (model
       skipped the fence)
    4. Heuristic: find the first `def <entry_point>` and take from there
       through the last contiguous indented line
    """
    if not text:
        return ""
    text = text.strip()

    # 1. ```python ... ```
    m = re.search(r"```python\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()

    # 2. Any ``` ... ```
    m = re.search(r"```\s*\n?(.*?)```", text, re.DOTALL)
    if m:
        body = m.group(1).strip()
        # Strip leading "python\n" if present
        if body.lower().startswith("python\n"):
            body = body[7:]
        return body.strip()

    # 3. Response starts with def or import — assume raw code
    if text.startswith(("def ", "from ", "import ", "class ")):
        return text

    # 4. Find the entry-point def signature
    m = re.search(rf"^(def\s+{re.escape(entry_point)}\s*\(.*$)", text, re.MULTILINE)
    if m:
        return text[m.start():]

    return ""


def run_test_in_subprocess(code: str, test: str, entry_point: str,
                           timeout: int = 10) -> tuple[bool, str]:
    """Execute the model's code + the unit test in a subprocess with timeout.

    Returns (passed, error_message).
    """
    # Build the full execution script:
    # - model's code
    # - test code (defines check function)
    # - call check(<entry_point>)
    full_program = (
        code + "\n\n" +
        test + "\n" +
        f"check({entry_point})\n"
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_program)
        script_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True, text=True, timeout=timeout,
        )
        if result.returncode == 0:
            return True, ""
        return False, (result.stderr or result.stdout or "no-stderr").strip()[:500]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, f"runner-error: {e}"
    finally:
        try:
            Path(script_path).unlink()
        except FileNotFoundError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("endpoint")
    ap.add_argument("label")
    ap.add_argument("--limit", type=int, default=164)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--model", default="")
    ap.add_argument("--exec-timeout", type=int, default=10)
    args = ap.parse_args()

    endpoint = args.endpoint.rstrip("/")
    thinking = not args.no_thinking
    label = args.label

    out_dir = Path("/media/ai/reports/chat-humaneval")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{label}.json"
    md_path = out_dir / f"{label}.md"
    samples_path = out_dir / f"{label}.samples.jsonl"

    print(f"[bench_chat_humaneval] endpoint:  {endpoint}/v1/chat/completions")
    print(f"[bench_chat_humaneval] label:     {label}")
    print(f"[bench_chat_humaneval] thinking:  {thinking}")
    print(f"[bench_chat_humaneval] limit:     {args.limit}")
    print(f"[bench_chat_humaneval] max_tok:   {args.max_tokens}")
    print()

    print("[bench_chat_humaneval] loading HumanEval...")
    problems = load_humaneval(args.limit)
    print(f"[bench_chat_humaneval] loaded:    {len(problems)} problems")
    print()

    n_total = 0
    n_passed = 0
    n_extract_miss = 0
    n_timeout = 0
    n_runtime_error = 0
    n_budget_hit = 0
    n_errors = 0
    total_elapsed = 0.0
    total_completion_tokens = 0
    total_reasoning_chars = 0

    t_start = time.time()
    samples_f = samples_path.open("w")

    for i, p in enumerate(problems):
        r = call_chat(endpoint, p["prompt"], args.model, thinking, args.max_tokens)
        budget_hit = r["completion_tokens"] >= args.max_tokens - 10 and not r["content"].strip()

        if r["error"]:
            n_errors += 1
            extracted = ""
            passed = False
            err_msg = f"api-error: {r['error']}"
        else:
            extracted = extract_code(r["content"], p["entry_point"])
            if not extracted:
                # Try reasoning_content as fallback (thinking-on with empty content)
                extracted = extract_code(r["reasoning_content"], p["entry_point"])
            if not extracted:
                passed = False
                err_msg = "extract-miss"
                n_extract_miss += 1
            else:
                passed, err_msg = run_test_in_subprocess(
                    extracted, p["test"], p["entry_point"], args.exec_timeout
                )
                if not passed:
                    if "TIMEOUT" in err_msg:
                        n_timeout += 1
                    else:
                        n_runtime_error += 1

        if passed:
            n_passed += 1
        n_total += 1
        total_elapsed += r["elapsed"]
        total_completion_tokens += r["completion_tokens"]
        total_reasoning_chars += len(r["reasoning_content"])
        if budget_hit:
            n_budget_hit += 1

        json.dump({
            "i": i,
            "task_id": p["task_id"],
            "entry_point": p["entry_point"],
            "passed": passed,
            "extracted_code": extracted[:5000],
            "err_msg": err_msg,
            "elapsed": r["elapsed"],
            "completion_tokens": r["completion_tokens"],
            "reasoning_chars": len(r["reasoning_content"]),
            "budget_hit": budget_hit,
            "content": r["content"][:3000],
            "reasoning_content": r["reasoning_content"][:2000],
        }, samples_f)
        samples_f.write("\n")
        samples_f.flush()

        marker = "PASS" if passed else ("ERR " if r["error"] else "fail")
        print(f"  [{i+1:3}/{len(problems)}] {marker} {p['task_id']:>15}  "
              f"{r['elapsed']:5.1f}s  {r['completion_tokens']:>5}tok  "
              f"{('  ' + err_msg) if (not passed and not r['error']) else ''}")

    samples_f.close()
    t_end = time.time()

    pass_at_1 = n_passed / n_total if n_total else 0
    summary = {
        "label": label,
        "endpoint": endpoint,
        "thinking_enabled": thinking,
        "task": "humaneval",
        "n_total": n_total,
        "n_passed": n_passed,
        "pass_at_1": pass_at_1,
        "n_extract_miss": n_extract_miss,
        "n_timeout": n_timeout,
        "n_runtime_error": n_runtime_error,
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
        f.write(f"# bench_chat_humaneval — {label}\n\n")
        f.write(f"- **Endpoint**: `{endpoint}/v1/chat/completions`\n")
        f.write(f"- **Thinking**: `{thinking}`\n")
        f.write(f"- **Task**: HumanEval, n={n_total}\n")
        f.write(f"- **pass@1**: **{pass_at_1:.1%}** ({n_passed}/{n_total})\n")
        f.write(f"- **Extract misses**: {n_extract_miss}\n")
        f.write(f"- **Timeouts**: {n_timeout}\n")
        f.write(f"- **Runtime errors**: {n_runtime_error}\n")
        f.write(f"- **Budget-cap hits**: {n_budget_hit}\n")
        f.write(f"- **Errors**: {n_errors}\n")
        f.write(f"- **Mean wall/Q**: {summary['mean_elapsed_per_q']:.1f}s\n")
        f.write(f"- **Total wall**: {summary['wall_seconds']:.0f}s ({summary['wall_seconds']/60:.1f}m)\n")
        f.write(f"- **Samples**: `{samples_path}`\n")

    print()
    print("============================================================")
    print(f"[bench_chat_humaneval] pass@1:           {pass_at_1:.1%} ({n_passed}/{n_total})")
    print(f"[bench_chat_humaneval] extract misses:   {n_extract_miss}")
    print(f"[bench_chat_humaneval] timeouts:         {n_timeout}")
    print(f"[bench_chat_humaneval] runtime errors:   {n_runtime_error}")
    print(f"[bench_chat_humaneval] budget-cap hits:  {n_budget_hit}")
    print(f"[bench_chat_humaneval] errors:           {n_errors}")
    print(f"[bench_chat_humaneval] wall:             {summary['wall_seconds']:.0f}s ({summary['wall_seconds']/60:.1f}m)")
    print(f"[bench_chat_humaneval] outputs:          {json_path}")
    print("============================================================")

    sys.exit(0 if n_errors == 0 else 1)


if __name__ == "__main__":
    main()
