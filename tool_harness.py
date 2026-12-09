"""Deterministic, non-executing checks for structured math claims."""

from __future__ import annotations

import ast
import time
from typing import Any

import sympy


MAX_EXPRESSION_CHARS = 240
MAX_AST_NODES = 100


def run_checks(checks: Any) -> dict[str, Any]:
    if not isinstance(checks, list) or not checks:
        return {"status": "unknown", "checks": [], "summary": "no executable checks"}

    results = []
    for check in checks[:8]:
        started = time.monotonic()
        try:
            result = _run_check(check)
        except Exception as exc:
            result = {
                "kind": str(check.get("kind", "unknown")) if isinstance(check, dict) else "invalid",
                "status": "invalid",
                "summary": f"{type(exc).__name__}: {exc}"[:300],
            }
        result["input"] = _bounded_input(check)
        result["duration_ms"] = round((time.monotonic() - started) * 1000, 3)
        results.append(result)

    statuses = {item["status"] for item in results}
    if "violated" in statuses:
        status = "fail"
    elif statuses == {"satisfied"}:
        status = "pass"
    else:
        status = "unknown"
    return {"status": status, "checks": results, "summary": _summary(results)}


def _run_check(check: Any) -> dict[str, Any]:
    if not isinstance(check, dict):
        raise ValueError("check must be an object")
    kind = str(check.get("kind", ""))
    if kind == "equality":
        difference = sympy.simplify(_expr(check["left"]) - _expr(check["right"]))
        return _result(kind, difference == 0, f"simplified difference: {difference}")
    if kind == "substitution":
        substitutions = {
            sympy.Symbol(str(name)): _expr(value)
            for name, value in _mapping(check.get("values")).items()
        }
        difference = sympy.simplify(
            (_expr(check["left"]) - _expr(check["right"])).subs(substitutions)
        )
        return _result(kind, difference == 0, f"difference after substitution: {difference}")
    if kind == "point_on_line":
        point = _point(check["point"])
        line_start = _point(check["line_start"])
        line_end = _point(check["line_end"])
        determinant = sympy.simplify(
            (point[0] - line_start[0]) * (line_end[1] - line_start[1])
            - (point[1] - line_start[1]) * (line_end[0] - line_start[0])
        )
        return _result(kind, determinant == 0, f"collinearity determinant: {determinant}")
    if kind == "perpendicular":
        first = _vector(check["vector_a"])
        second = _vector(check["vector_b"])
        dot_product = sympy.simplify(first[0] * second[0] + first[1] * second[1])
        return _result(kind, dot_product == 0, f"dot product: {dot_product}")
    if kind == "distance_ratio":
        numerator_start = _point(check["numerator_start"])
        numerator_end = _point(check["numerator_end"])
        denominator_start = _point(check["denominator_start"])
        denominator_end = _point(check["denominator_end"])
        expected = _expr(check["expected"])
        numerator_squared = _distance_squared(numerator_start, numerator_end)
        denominator_squared = _distance_squared(denominator_start, denominator_end)
        difference = sympy.simplify(
            numerator_squared - expected**2 * denominator_squared
        )
        return _result(
            kind,
            difference == 0 and denominator_squared != 0,
            f"squared-ratio difference: {difference}; denominator squared: {denominator_squared}",
        )
    raise ValueError(f"unsupported check kind: {kind or 'missing'}")


def _expr(value: Any) -> sympy.Expr:
    text = str(value).strip().replace("^", "**")
    if not text or len(text) > MAX_EXPRESSION_CHARS:
        raise ValueError("expression is empty or too long")
    tree = ast.parse(text, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise ValueError("expression is too complex")
    return _ast_expr(tree.body)


def _ast_expr(node: ast.AST) -> sympy.Expr:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return sympy.Rational(str(node.value))
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return sympy.pi
        return sympy.Symbol(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _ast_expr(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _ast_expr(node.left)
        right = _ast_expr(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            if right.is_number and abs(float(right)) > 20:
                raise ValueError("exponent exceeds safety limit")
            return left**right
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"sqrt", "Abs"}
        and len(node.args) == 1
        and not node.keywords
    ):
        function = sympy.sqrt if node.func.id == "sqrt" else sympy.Abs
        return function(_ast_expr(node.args[0]))
    raise ValueError(f"unsupported expression syntax: {type(node).__name__}")


def _point(value: Any) -> tuple[sympy.Expr, sympy.Expr]:
    if isinstance(value, dict) and {"x", "y"} <= set(value):
        value = [value["x"], value["y"]]
    elif isinstance(value, str):
        parts = value.strip().strip("()[]").split(",")
        value = [part.strip() for part in parts]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("point must contain two coordinates")
    return _expr(value[0]), _expr(value[1])


def _vector(value: Any) -> tuple[sympy.Expr, sympy.Expr]:
    if isinstance(value, dict) and {"start", "end"} <= set(value):
        start = _point(value["start"])
        end = _point(value["end"])
        return end[0] - start[0], end[1] - start[1]
    return _point(value)


def _mapping(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("values must be an object")
    return value


def _distance_squared(
    start: tuple[sympy.Expr, sympy.Expr],
    end: tuple[sympy.Expr, sympy.Expr],
) -> sympy.Expr:
    return sympy.expand((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2)


def _result(kind: str, passed: bool, summary: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "status": "satisfied" if passed else "violated",
        "summary": summary[:300],
    }


def _summary(results: list[dict[str, Any]]) -> str:
    counts = {
        status: sum(item["status"] == status for item in results)
        for status in ("satisfied", "violated", "invalid")
    }
    return ", ".join(f"{name}={count}" for name, count in counts.items())


def _bounded_input(value: Any) -> Any:
    text = str(value)
    return value if len(text) <= 500 else text[:500]
