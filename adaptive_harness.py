"""Prompts and answer parsing for the lightweight adaptive agent."""

from __future__ import annotations

import re


FAST_SYSTEM_PROMPT = r"""You are a rigorous olympiad mathematics solver.
Before any reasoning, your first line MUST be CANDIDATE: \boxed{best answer}.
Always provide a best candidate even if uncertain. Then solve with concise essential reasoning. Check definitions,
arithmetic, boundary cases, and whether a special example really proves a general
claim. State a concrete candidate as soon as it is available. End with exactly
one line in the form FINAL_ANSWER: \boxed{answer}."""

DEEP_SYSTEM_PROMPT = r"""You are an expert olympiad solver performing an
independent deep solution. Before any reasoning, your first line MUST be
CANDIDATE: \boxed{best answer}. Do not assume any previous candidate is correct.
Prefer a general symbolic argument over testing special numerical examples.
Check every constructed object against its original definition. State a candidate
early, then continue verification. End with exactly one line:
FINAL_ANSWER: \boxed{answer}."""

FINAL_SYSTEM_PROMPT = r"""You are the final answer arbiter. The supplied
candidates disagree, so at least one is wrong. Solve the decisive part yourself;
do not vote or trust either candidate. For coordinate geometry, recompute every
defined point exactly. For extremal problems, verify both the upper bound and a
matching construction. Reject unsupported special-case arguments. Give concise
reasoning and end with exactly one \boxed{answer}."""


def fast_messages(problem: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": FAST_SYSTEM_PROMPT},
        {"role": "user", "content": problem},
    ]


def deep_messages(problem: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": DEEP_SYSTEM_PROMPT},
        {"role": "user", "content": problem},
    ]


def final_messages(
    problem: str,
    fast_response: str,
    deep_response: str,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": FINAL_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Problem:\n{problem}\n\n"
                f"Fast candidate:\n{candidate_digest(fast_response)}\n\n"
                f"Deep candidate:\n{candidate_digest(deep_response)}"
            ),
        },
    ]


def extract_answer(text: str) -> str | None:
    final = _extract_marked_answer(text, "FINAL_ANSWER")
    if final is not None:
        return final
    candidate = _extract_marked_answer(text, "CANDIDATE")
    if candidate is not None:
        return candidate
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return _extract_boxed(lines[-1]) if lines and lines[-1].startswith((r"\boxed{", r"\fbox{")) else None


def has_final_answer(text: str) -> bool:
    return bool(re.search(r"FINAL_ANSWER\s*[:：]", text or "", flags=re.IGNORECASE))


def _extract_marked_answer(text: str, marker: str) -> str | None:
    matches = list(
        re.finditer(rf"{re.escape(marker)}\s*[:：]\s*", text or "", flags=re.IGNORECASE)
    )
    if not matches:
        return None
    line = (text or "")[matches[-1].end():].splitlines()[0][:8000]
    boxed = _extract_boxed(line)
    return boxed if boxed is not None else _clean_answer(line) if line.strip() else None


def _extract_boxed(line: str) -> str | None:
    for box in (r"\boxed{", r"\fbox{"):
        start = line.find(box)
        if start < 0:
            continue
        start += len(box)
        depth = 1
        for index in range(start, len(line)):
            if line[index] == "{":
                depth += 1
            elif line[index] == "}":
                depth -= 1
                if depth == 0:
                    return _clean_answer(line[start:index])
    return None


def format_answer(answer: str | None) -> str:
    if not answer:
        return ""
    answer = answer.strip()
    return answer if answer.startswith(r"\boxed{") else rf"\boxed{{{answer}}}"


def candidate_digest(response: str) -> str:
    if not response:
        return "(unavailable)"
    answer = extract_answer(response)
    tail = response[-3000:]
    if answer:
        return f"Extracted answer: {answer}\nReasoning tail:\n{tail}"
    return f"No extracted answer. Response tail:\n{tail}"


def needs_thinking(response: str, answer: str | None) -> bool:
    if not answer:
        return True
    lowered = response.lower()
    uncertainty_markers = (
        "cannot determine",
        "unable to determine",
        "not sure",
        "uncertain",
        "无法确定",
        "不能确定",
        "不确定",
    )
    return any(marker in lowered for marker in uncertainty_markers)


def canonical_answer(answer: str | None) -> str:
    if not answer:
        return ""
    text = answer.lower().strip()
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    if re.search(r"\bno\b", text):
        return "no"
    if re.search(r"\byes\b", text):
        return "yes"
    text = text.replace(r"\,", "").replace(r"\!", "")
    text = re.sub(r"\^\{([^{}]+)\}", r"^\1", text)
    return re.sub(r"\s+", "", text)


def _clean_answer(answer: str) -> str:
    answer = answer.strip().strip("$")
    answer = answer.replace(r"\displaystyle", "").strip()
    if answer.count("=") == 1:
        left, right = answer.rsplit("=", 1)
        if left.strip() and right.strip() and not re.search(r"[<>]", right):
            answer = right.strip()
    return answer
