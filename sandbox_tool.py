"""Restricted execution for model-generated finite mathematical experiments."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any


ALLOWED_IMPORTS = {
    "collections",
    "decimal",
    "fractions",
    "functools",
    "itertools",
    "math",
    "statistics",
    "sympy",
}
BLOCKED_CALLS = {
    "__import__",
    "breakpoint",
    "compile",
    "dir",
    "eval",
    "exec",
    "exit",
    "globals",
    "help",
    "input",
    "locals",
    "open",
    "quit",
    "vars",
}
BLOCKED_ATTRIBUTES = {
    "connect",
    "fork",
    "kill",
    "popen",
    "remove",
    "rename",
    "rmdir",
    "spawn",
    "system",
    "unlink",
}
SOLVER_HELPERS = """
def solve_integer_linear(bounds, constraints, objective, maximize=True):
    import z3 as _z3

    variables = [_z3.Int(f"_solver_x_{index}") for index in range(len(bounds))]
    optimizer = _z3.Optimize()
    for variable, (lower, upper) in zip(variables, bounds):
        optimizer.add(variable >= int(lower), variable <= int(upper))

    def linear_expression(coefficients):
        return _z3.Sum([
            int(coefficient) * variables[int(index)]
            for index, coefficient in coefficients.items()
        ])

    for coefficients, relation, rhs in constraints:
        expression = linear_expression(coefficients)
        if relation == "<=":
            optimizer.add(expression <= int(rhs))
        elif relation == "==":
            optimizer.add(expression == int(rhs))
        elif relation == ">=":
            optimizer.add(expression >= int(rhs))
        else:
            raise ValueError(f"unsupported relation: {relation}")

    objective_expression = linear_expression(objective)
    if maximize:
        optimizer.maximize(objective_expression)
    else:
        optimizer.minimize(objective_expression)
    assert optimizer.check() == _z3.sat
    model = optimizer.model()
    assignment = [
        model.eval(variable, model_completion=True).as_long()
        for variable in variables
    ]
    optimum = sum(
        int(coefficient) * assignment[int(index)]
        for index, coefficient in objective.items()
    )
    return assignment, optimum
"""


def extract_python_code(response: str) -> str | None:
    matches = re.findall(r"```(?:python)?\s*(.*?)```", response, flags=re.DOTALL | re.IGNORECASE)
    if not matches:
        return None
    return max(matches, key=len).strip()


def validate_code(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, f"syntax error: {exc.msg}"

    if len(list(ast.walk(tree))) > 2500:
        return False, "program is too large"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".", 1)[0] not in ALLOWED_IMPORTS for alias in node.names):
                return False, "import is not allowed"
        elif isinstance(node, ast.ImportFrom):
            if not node.module or node.module.split(".", 1)[0] not in ALLOWED_IMPORTS:
                return False, "import is not allowed"
        elif isinstance(node, ast.Name) and node.id in BLOCKED_CALLS:
            return False, f"name {node.id} is not allowed"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in BLOCKED_ATTRIBUTES:
                return False, f"attribute {node.attr} is not allowed"
    return True, "accepted"


def execute_python(response: str, timeout_seconds: int = 8) -> dict[str, Any]:
    code = extract_python_code(response)
    if not code:
        return {
            "status": "unknown",
            "summary": "no Python code block",
            "output": "",
            "code_excerpt": response[:4000],
        }
    valid, reason = validate_code(code)
    if not valid:
        return {
            "status": "invalid",
            "summary": reason,
            "output": "",
            "code_excerpt": code[:4000],
        }

    started = time.monotonic()
    executable_code = f"{SOLVER_HELPERS}\n{code}"
    try:
        with tempfile.TemporaryDirectory(prefix="math-agent-") as workdir:
            completed = subprocess.run(
                [sys.executable, "-I", "-c", executable_code],
                cwd=workdir,
                env={"PYTHONHASHSEED": "0"},
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                preexec_fn=_resource_limits if os.name == "posix" else None,
            )
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "summary": f"program exceeded {timeout_seconds}s",
            "output": "",
            "duration_ms": round((time.monotonic() - started) * 1000),
        }
    except Exception as exc:
        return {
            "status": "error",
            "summary": f"{type(exc).__name__}: {exc}",
            "output": "",
            "duration_ms": round((time.monotonic() - started) * 1000),
        }

    stdout = completed.stdout[-20000:]
    stderr = completed.stderr[-2000:]
    status = "pass" if completed.returncode == 0 and stdout.strip() else "fail"
    summary = f"exit={completed.returncode}, stdout_chars={len(stdout)}, stderr={stderr!r}"
    return {
        "status": status,
        "summary": summary[:1000],
        "output": stdout,
        "duration_ms": round((time.monotonic() - started) * 1000),
    }


def _resource_limits() -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))
        resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
    except (ImportError, OSError, ValueError):
        pass
