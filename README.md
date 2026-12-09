# shuqiyuan: A Multi-Route Math Reasoning Agent

[中文](README.zh-CN.md) | **English**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)

A model-agnostic orchestration layer for competition-style mathematical problem solving. It runs independent reasoning routes, enforces an answer contract, votes on candidates, escalates disagreements to an independent adjudicator, and can verify finite computations with a restricted Python sandbox.

> **Scope.** This is a team competition implementation, not a trained model and not a benchmark leaderboard entry. The repository contains no evaluation datasets, model weights, or accuracy claims. The Python sandbox is a guardrail, not a security boundary.

## How it works

```text
problem + metadata
      │
      ├─ task profiling
      ├─ constructive route ─┐
      └─ skeptical route ────┴─ answer extraction + [ANS] slots
                                    │
                              consensus voting (≥ 2 agree)
                                    │
             ┌──────────────────────┴──────────────────────┐
       finite / computational                        otherwise
       restricted Python run                     structural route
             └──────────────────────┬──────────────────────┘
                            conflict detection
                                    │
                        adjudication / recovery
                                    │
                    final response + structured trace
```

The agent does **not** call a model itself. You pass in a small client object, so any OpenAI-compatible API, local model, or test double can be used.

## Modules

| Module | Responsibility |
|---|---|
| [`user_agent.py`](user_agent.py) | Orchestration, call budget, trace collection, result assembly, and `ReasoningAgent.solve()`. |
| [`reasoning_harness.py`](reasoning_harness.py) | Task profiling, prompts, answer extraction/normalization, voting, fallback, and final formatting. |
| [`sandbox_tool.py`](sandbox_tool.py) | Python block extraction, AST validation, restricted subprocess execution, and a Z3 integer-linear helper. |
| [`tool_harness.py`](tool_harness.py) | SymPy-based deterministic checks for equality, substitution, collinearity, perpendicularity, and distance ratios. |
| [`adaptive_harness.py`](adaptive_harness.py) | Legacy boxed-answer parsing; only `extract_answer` is reused by the main flow. |

## Requirements

- Python 3.10+
- `pip install -r requirements.txt`

`sympy` is required by the deterministic checker. `z3-solver` is only needed when generated code calls the provided `solve_integer_linear` helper.

## Usage

Implement the client contract:

```python
class MyClient:
    # Optional: lets the agent pass thinking_override when the attribute exists.
    thinking_mode = False
    # Optional: set True if your API truncated the response.
    last_response_truncated = False

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        thinking_override: bool | None = None,
    ) -> str:
        # Call your model here and return plain text.
        ...
```

Then run:

```python
from user_agent import ReasoningAgent

agent = ReasoningAgent(
    MyClient(),
    max_model_calls=4,
    solve_max_tokens=131072,
    review_max_tokens=16384,
    slow_route_ms=180_000,
)

result = agent.solve(
    problem="Find all positive integers n such that n^2 + 1 is a perfect square.",
    metadata={"idx": 1, "subject": "number theory", "answer_type": ["INT"]},
)

print(result["final_response"])
print(result["validation_status"], result["model_calls"])
```

The returned dictionary contains:

| Key | Meaning |
|---|---|
| `final_response` | Text ending with `FINAL_ANSWER: \boxed{...}`. |
| `trace` | Structured stage-by-stage events. |
| `route` | Detected task type. |
| `domain` | Detected domain. |
| `model_calls` | Number of model calls consumed. |
| `validation_status` | `consensus`, `adjudicated`, `verified`, or `unverified`. |

The default budget is **4 model calls** (`max_model_calls`, range 1–4).

## Project structure

```text
shuqiyuan/
├── .gitignore
├── requirements.txt
├── user_agent.py
├── reasoning_harness.py
├── sandbox_tool.py
├── tool_harness.py
├── adaptive_harness.py
└── 技术报告.md
```

## Limitations

- **The sandbox is not a security boundary.** AST checks block common dangerous imports and calls, but not every dynamic escape (`getattr`, `__builtins__`, etc.). Do not run untrusted code.
- **Platform portability.** POSIX resource limits apply only on POSIX systems; on Windows the sandbox relies on the subprocess timeout.
- **No mathematical equivalence.** Normalization handles common LaTeX differences but does not prove `1/2 == 0.5 == \frac{1}{2}`.
- **No API retry or global deadline.** Client errors are recorded in the trace, but there is no retry policy or end-to-end time budget.
- **Trace is not redacted.** Error and tool summaries can contain exception text or stderr.
- **Legacy / experimental paths.** Most of `adaptive_harness.py` is legacy, and `CHECKS_JSON` in `tool_harness.py` is not prompted by the main flow.
- **Output edge case.** When the reasoning text is empty, `format_final_response` may return only `\boxed{...}` without the `FINAL_ANSWER:` prefix.

## Documentation

- [`技术报告.md`](技术报告.md) — detailed Chinese technical report covering the full pipeline, edge cases, and known issues.

## Acknowledgements

Built with [SymPy](https://www.sympy.org/) and [Z3](https://github.com/Z3Prover/z3). The project uses only public libraries; no third-party source code is vendored.

## License

No license has been granted. This is a team competition work shared privately for review; do not redistribute.
