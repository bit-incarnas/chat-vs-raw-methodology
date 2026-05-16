#!/usr/bin/env python3
"""bench_chat_math.py — math-bench via /v1/chat/completions with thinking-on.

Built 2026-05-15 to investigate why the May 13 35B Q8 lm-eval gsm8k scored
35%/38% (suspected: lm-eval uses /v1/completions raw mode which can't
activate thinking via chat template). This bench uses /v1/chat/completions
with enable_thinking=true so the model's reasoning machinery engages.

Loads gsm8k test split, sends each problem as a chat message, parses the
final numeric answer, scores against the gold answer.

Usage:
    tools/bench_chat_math.py <endpoint_url> <label> [--limit N]

Default limit: 100 (matches May 13 lm-eval default subset for direct compare).

Output: reports/chat-math/<label>.json + .md
"""
from __future__ import annotations
import argparse
import json
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


def load_gsm8k(limit: int) -> list[dict]:
    """Load gsm8k test split. Tries HF datasets first, falls back to local cache."""
    try:
        from datasets import load_dataset
        ds = load_dataset("gsm8k", "main", split="test")
        return [{"question": ex["question"], "answer": ex["answer"]} for ex in ds.select(range(min(limit, len(ds))))]
    except Exception as e:
        print(f"[bench_chat_math] error loading gsm8k: {e}", file=sys.stderr)
        sys.exit(2)


def load_math500(limit: int) -> list[dict]:
    """Load MATH-500 from HuggingFaceH4/MATH-500. Competition-level math
    (algebra, geometry, number theory, precalc, etc). Much harder than gsm8k
    — frontier models score 30-70%.

    Returns full problems including LaTeX answers — the latex_equivalent()
    comparator handles equivalence checking via sympy.parsing.latex."""
    try:
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        out = []
        for ex in ds.select(range(min(limit, len(ds)))):
            # Keep the raw answer (LaTeX or numeric); latex_equivalent handles both.
            out.append({
                "question": ex["problem"],
                "answer": f"#### {ex['answer']}",
                "subject": ex.get("subject", ""),
                "level": ex.get("level", 0),
            })
        return out
    except Exception as e:
        print(f"[bench_chat_math] error loading MATH-500: {e}", file=sys.stderr)
        sys.exit(2)


_LATEX_AVAILABLE = None


def _latex_available() -> bool:
    """Check once whether sympy.parsing.latex can be imported (needs antlr4)."""
    global _LATEX_AVAILABLE
    if _LATEX_AVAILABLE is None:
        try:
            from sympy.parsing.latex import parse_latex  # noqa: F401
            _LATEX_AVAILABLE = True
        except (ImportError, Exception):
            _LATEX_AVAILABLE = False
    return _LATEX_AVAILABLE


def _strip_latex_wrappers(s: str) -> str:
    """Strip LaTeX presentation wrappers (\\boxed{}, $, $$, \\text{})."""
    if not s:
        return ""
    s = s.strip()
    # Outer $ / $$ delimiters
    if (s.startswith("$$") and s.endswith("$$")) or (s.startswith("$") and s.endswith("$")):
        s = s.strip("$").strip()
    # \boxed{X} or \boxed X
    m = re.match(r"\\boxed\s*\{(.+)\}\s*$", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    # \text{X}
    m = re.match(r"\\text\s*\{(.+)\}\s*$", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    return s


def latex_equivalent(model_answer: str, gold: str) -> bool:
    """Return True iff model_answer represents the same value/expression as gold.

    Strategy:
    1. Strip presentation wrappers (\\boxed{}, $, $$, \\text{}).
    2. Direct string equality (after normalization).
    3. Numeric float compare (handles 0.5 vs 1/2 via float of model answer).
    4. Sympy LaTeX parse + symbolic equivalence (handles fractions, surds,
       simple algebraic expressions like 'p - q' vs 'p-q').
    5. Final fallback: string-equality on whitespace-stripped form.

    Designed for MATH-500 answer comparison. Not bulletproof — coordinates
    like (3, π/2) and unusual notation may slip through. Surface false-negs
    via the samples.jsonl and iterate via rescorer.
    """
    if model_answer is None:
        return False
    a = _strip_latex_wrappers(model_answer).replace(" ", "")
    b = _strip_latex_wrappers(gold).replace(" ", "")
    if not a or not b:
        return False
    if a == b:
        return True
    # Numeric path
    try:
        if float(a) == float(b):
            return True
    except (ValueError, TypeError):
        pass
    # Fraction-as-string (e.g. "1/2" vs "1/2" or "0.5")
    try:
        from fractions import Fraction
        if Fraction(a) == Fraction(b):
            return True
    except (ValueError, ZeroDivisionError, TypeError):
        pass
    # Sympy path
    if _latex_available():
        try:
            from sympy.parsing.latex import parse_latex
            import sympy
            ea = parse_latex(_strip_latex_wrappers(model_answer))
            eb = parse_latex(_strip_latex_wrappers(gold))
            diff = sympy.simplify(ea - eb)
            if diff == 0:
                return True
        except Exception:
            pass
    return False


def extract_math500_answer(text: str) -> str | None:
    """Extract a MATH-500-style final answer. Prefers \\boxed{...} (standard
    competition-math marker)."""
    if not text:
        return None
    # \boxed{...} — handle nested braces with a balanced match
    idx = text.rfind("\\boxed{")
    if idx >= 0:
        # Find matching closing brace
        start = idx + len("\\boxed{")
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start:i - 1].strip()
    # Fallback to the regular extract_answer (numeric/markdown-bold/etc)
    return extract_answer(text)


_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def extract_answer(text: str) -> str | None:
    """Extract a numeric answer from model response.

    Strategy in priority order:
    1. gsm8k canonical "#### N" marker (if present)
    2. Explicit "final answer / the answer is N" phrasing
    3. Last bold-emphasized number (Qwen3.6 tends to bold the final result)
    4. Last number on the last non-empty line of the response
    5. Fallback to overall-last number in the response
    """
    if not text:
        return None
    text = text.strip()

    # 1. gsm8k canonical
    m = re.search(r"####\s*(" + _NUM + r")", text)
    if m:
        return m.group(1).replace(",", "")

    # 2. Explicit final-answer phrasing
    m = list(re.finditer(
        r"(?:final answer|the answer|answer)\s*(?:is)?\s*:?\s*\**\s*\$?\s*(" + _NUM + r")",
        text, re.IGNORECASE))
    if m:
        return m[-1].group(1).replace(",", "")

    # 3. Last bold-emphasized number (markdown ** ** pattern)
    m = list(re.finditer(r"\*\*\s*\$?\s*(" + _NUM + r")\s*[^*]*\*\*", text))
    if m:
        return m[-1].group(1).replace(",", "")

    # 4. Last number on the last non-empty paragraph
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if paragraphs:
        nums = re.findall(_NUM, paragraphs[-1])
        if nums:
            return nums[-1].replace(",", "")

    # 5. Overall fallback
    nums = re.findall(_NUM, text)
    return nums[-1].replace(",", "") if nums else None


def gold_answer(answer_field: str) -> str:
    """Extract gold answer from a `... #### <answer> ...` formatted field.
    For gsm8k the answer is numeric; for MATH-500 (which our loader prefixes
    with ####) the answer can be a LaTeX expression. We take everything after
    #### up to end-of-string, stripped."""
    if "####" in answer_field:
        return answer_field.split("####", 1)[1].strip()
    return answer_field.strip()


def call_chat(endpoint: str, question: str, model: str, thinking: bool,
              max_tokens: int = 4096, temperature: float = 0.0,
              timeout: int = 600, system: str = "") -> dict:
    """Send chat completion request, return parsed dict.

    Returns {content, reasoning_content, elapsed, error}.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": question})
    body = {
        "messages": messages,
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
    ap.add_argument("--no-thinking", action="store_true",
                    help="Disable thinking via chat_template_kwargs (control variant)")
    ap.add_argument("--model", default="",
                    help="Model id to send in request (default: empty, server picks)")
    ap.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math500"],
                    help="Which math dataset to bench (default gsm8k)")
    args = ap.parse_args()

    endpoint = args.endpoint.rstrip("/")
    thinking = not args.no_thinking
    label = args.label

    out_dir = Path("/media/ai/reports/chat-math")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{label}.json"
    md_path = out_dir / f"{label}.md"
    samples_path = out_dir / f"{label}.samples.jsonl"

    print(f"[bench_chat_math] endpoint:  {endpoint}/v1/chat/completions")
    print(f"[bench_chat_math] label:     {label}")
    print(f"[bench_chat_math] thinking:  {thinking}")
    print(f"[bench_chat_math] limit:     {args.limit}")
    print(f"[bench_chat_math] max_tok:   {args.max_tokens}")
    print()

    print(f"[bench_chat_math] loading {args.dataset}...")
    if args.dataset == "math500":
        problems = load_math500(args.limit)
    else:
        problems = load_gsm8k(args.limit)
    print(f"[bench_chat_math] loaded:    {len(problems)} {args.dataset} problems")
    print()

    n_correct = 0
    n_total = 0
    total_elapsed = 0.0
    total_completion_tokens = 0
    total_reasoning_chars = 0
    n_with_thinking = 0
    n_errors = 0

    t_start = time.time()
    samples_f = samples_path.open("w")

    # MATH-500 needs an explicit format instruction so the model uses \boxed{}
    # for its final answer; otherwise the LaTeX extractor can't reliably find
    # the answer in the natural-language response.
    system_prompt = ""
    if args.dataset == "math500":
        system_prompt = (
            "Solve the problem step by step. Put your final answer inside "
            "\\boxed{...}. Do not include extra text after the boxed answer."
        )

    for i, p in enumerate(problems):
        gold = gold_answer(p["answer"])
        r = call_chat(endpoint, p["question"], args.model, thinking, args.max_tokens, system=system_prompt)
        if r["error"]:
            n_errors += 1
            extracted = None
            correct = False
        elif args.dataset == "math500":
            extracted = extract_math500_answer(r["content"])
            correct = latex_equivalent(extracted, gold)
        else:
            extracted = extract_answer(r["content"])
            correct = (extracted == gold) if extracted is not None else False

        if correct:
            n_correct += 1
        n_total += 1
        total_elapsed += r["elapsed"]
        total_completion_tokens += r["completion_tokens"]
        total_reasoning_chars += len(r["reasoning_content"])
        if r["reasoning_content"]:
            n_with_thinking += 1

        json.dump({
            "i": i,
            "question": p["question"],
            "gold": gold,
            "extracted": extracted,
            "correct": correct,
            "elapsed": r["elapsed"],
            "completion_tokens": r["completion_tokens"],
            "reasoning_chars": len(r["reasoning_content"]),
            "content": r["content"],
            "reasoning_content": r["reasoning_content"][:2000],
            "error": r["error"],
        }, samples_f)
        samples_f.write("\n")
        samples_f.flush()

        marker = "PASS" if correct else ("ERR " if r["error"] else "fail")
        print(f"  [{i+1:3}/{len(problems)}] {marker} gold={gold:>8} got={str(extracted):>8}  "
              f"{r['elapsed']:5.1f}s  {r['completion_tokens']:>5}tok  "
              f"think={len(r['reasoning_content']):>6}c")

    samples_f.close()
    t_end = time.time()

    accuracy = n_correct / n_total if n_total else 0.0
    summary = {
        "label": label,
        "endpoint": endpoint,
        "thinking_enabled": thinking,
        "task": args.dataset,
        "n_total": n_total,
        "n_correct": n_correct,
        "accuracy": accuracy,
        "n_errors": n_errors,
        "n_with_thinking_trace": n_with_thinking,
        "mean_elapsed_per_q": total_elapsed / n_total if n_total else 0,
        "mean_completion_tokens": total_completion_tokens / n_total if n_total else 0,
        "mean_reasoning_chars": total_reasoning_chars / n_total if n_total else 0,
        "wall_seconds": t_end - t_start,
        "samples_path": str(samples_path),
    }
    json.dump(summary, json_path.open("w"), indent=2)

    with md_path.open("w") as f:
        f.write(f"# bench_chat_math — {label}\n\n")
        f.write(f"- **Endpoint**: `{endpoint}/v1/chat/completions`\n")
        f.write(f"- **Thinking**: `{thinking}`\n")
        f.write(f"- **Task**: gsm8k test, n={n_total}\n")
        f.write(f"- **Accuracy**: **{accuracy:.1%}** ({n_correct}/{n_total})\n")
        f.write(f"- **Errors**: {n_errors}\n")
        f.write(f"- **Mean wall/Q**: {summary['mean_elapsed_per_q']:.1f}s\n")
        f.write(f"- **Mean completion tokens**: {summary['mean_completion_tokens']:.0f}\n")
        f.write(f"- **Mean reasoning chars**: {summary['mean_reasoning_chars']:.0f}\n")
        f.write(f"- **Total wall**: {summary['wall_seconds']:.0f}s ({summary['wall_seconds']/60:.1f}m)\n")
        f.write(f"- **Samples**: `{samples_path}`\n")

    print()
    print("============================================================")
    print(f"[bench_chat_math] accuracy: {accuracy:.1%} ({n_correct}/{n_total})")
    print(f"[bench_chat_math] errors:   {n_errors}")
    print(f"[bench_chat_math] wall:     {summary['wall_seconds']:.0f}s ({summary['wall_seconds']/60:.1f}m)")
    print(f"[bench_chat_math] outputs:  {json_path}")
    print("============================================================")

    sys.exit(0 if n_errors == 0 else 1)


if __name__ == "__main__":
    main()
