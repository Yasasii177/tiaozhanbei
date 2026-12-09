"""Task profiling, prompts, evidence checks, and answer selection."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from adaptive_harness import extract_answer


@dataclass(frozen=True)
class TaskProfile:
    domain: str
    task_type: str
    answer_form: str
    answer_types: tuple[str, ...]
    complexity: str
    obligations: tuple[str, ...]
    risks: tuple[str, ...]
    strategy_hints: tuple[str, ...]

    def prompt_block(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))


_SUBJECT_ALIASES = {
    "离散数学": "discrete_mathematics",
    "数值分析": "numerical_analysis",
    "测度积分": "measure_and_integration",
    "微分几何": "differential_geometry",
    "概率论": "probability_theory",
    "抽象代数": "abstract_algebra",
    "随机过程": "stochastic_processes",
    "复分析": "complex_analysis",
    "常微分方程": "ordinary_differential_equations",
    "统计推断": "statistical_inference",
    "泛函分析": "functional_analysis",
    "线性回归": "linear_regression",
    "偏微分方程": "partial_differential_equations",
    "非基础及进阶课程": "advanced_topics",
    "高等代数": "linear_algebra",
    "运筹学": "operations_research",
    "数学分析": "mathematical_analysis",
    "拓扑学": "topology",
}

_DOMAIN_KEYWORDS = {
    "statistical_inference": (
        "hypothesis test", "confidence interval", "significance level", "p-value",
        "unbiased estimator", "f-test", "t-test", "置信区间", "假设检验", "显著性",
    ),
    "linear_regression": (
        "linear regression", "least squares", "regression coefficient", "residual",
        "ordinary least squares", "线性回归", "最小二乘", "残差",
    ),
    "stochastic_processes": (
        "markov", "brownian", "poisson process", "martingale", "stationary process",
        "random walk", "马尔可夫", "布朗运动", "泊松过程", "鞅", "随机过程",
    ),
    "complex_analysis": (
        "holomorphic", "analytic function", "residue", "contour integral",
        "cauchy-riemann", "meromorphic", "复分析", "全纯", "留数", "围道积分",
    ),
    "partial_differential_equations": (
        "partial differential equation", "heat equation", "wave equation",
        "laplace equation", "偏微分方程", "热方程", "波动方程",
    ),
    "ordinary_differential_equations": (
        "ordinary differential equation", "initial value problem", "boundary value problem",
        "laplace transform", "常微分方程", "初值问题", "边值问题",
    ),
    "measure_and_integration": (
        "lebesgue", "measurable", "measure space", "almost everywhere",
        "dominated convergence", "monotone convergence", "测度", "可测", "勒贝格",
    ),
    "functional_analysis": (
        "banach", "hilbert", "bounded operator", "normed space", "functional analysis",
        "泛函分析", "巴拿赫", "希尔伯特", "有界算子",
    ),
    "differential_geometry": (
        "differential geometry", "manifold", "geodesic", "curvature", "tangent bundle",
        "metric tensor", "微分几何", "流形", "测地线", "曲率",
    ),
    "topology": (
        "topological", "compactness", "homeomorphism", "fundamental group",
        "拓扑", "紧致", "同胚", "基本群",
    ),
    "operations_research": (
        "linear programming", "simplex method", "transportation problem",
        "integer programming", "operations research", "运筹学", "线性规划", "单纯形",
    ),
    "numerical_analysis": (
        "numerical", "interpolation", "finite difference", "newton iteration",
        "euler's method", "simpson", "trapezoidal rule", "数值分析", "插值",
        "迭代法", "欧拉法", "辛普森",
    ),
    "abstract_algebra": (
        "group", "ring", "field", "ideal", "homomorphism", "isomorphism",
        "quotient group", "群", "环", "域", "理想", "同态",
    ),
    "linear_algebra": (
        "matrix", "determinant", "eigenvalue", "vector space", "linear transformation",
        "矩阵", "行列式", "特征值", "向量空间", "线性变换",
    ),
    "probability_theory": (
        "probability", "expectation", "variance", "random variable", "distribution",
        "概率", "期望", "方差", "随机变量", "分布",
    ),
    "mathematical_analysis": (
        "limit", "continuous", "differentiable", "series", "convergence",
        "极限", "连续", "可微", "级数", "收敛",
    ),
    "discrete_mathematics": (
        "graph", "coloring", "permutation", "combination", "subset", "recurrence",
        "count", "integer", "prime", "divisib", "modulo", "congru",
        "图", "染色", "排列", "组合", "计数", "整数", "素数", "整除", "同余",
    ),
}

_DOMAIN_GUIDANCE = {
    "discrete_mathematics": (
        "Define the counted objects precisely. Make cases exhaustive and disjoint; test small or "
        "degenerate instances, then prove the invariant, recurrence, or bijection."
    ),
    "numerical_analysis": (
        "Identify the exact numerical method and convention. Show the recurrence or quadrature rule, "
        "retain guard digits, and report the requested error or precision."
    ),
    "measure_and_integration": (
        "State measurability and integrability assumptions. Check the exact hypotheses of convergence "
        "theorems and distinguish pointwise, almost-everywhere, and norm convergence."
    ),
    "differential_geometry": (
        "Fix coordinates and sign conventions. Verify tangent, metric, curvature, and parametrization "
        "definitions before simplifying."
    ),
    "probability_theory": (
        "Specify the probability space, dependence assumptions, support, and parameter convention. "
        "Check normalization and limiting cases."
    ),
    "abstract_algebra": (
        "Work from the relevant group, ring, field, or module definitions. Verify closure, kernels, "
        "quotients, and theorem hypotheses rather than relying on analogy."
    ),
    "stochastic_processes": (
        "State the state space, transition law, filtration, and stationarity convention. Distinguish "
        "one-step quantities from long-run or entropy-rate quantities."
    ),
    "complex_analysis": (
        "Locate singularities and orientations explicitly. Check analyticity domains and all residue "
        "or contour-theorem hypotheses."
    ),
    "ordinary_differential_equations": (
        "Derive the general solution, apply every initial or boundary condition, and substitute the "
        "result back into the equation."
    ),
    "statistical_inference": (
        "State the statistic, null and alternative, tail convention, degrees-of-freedom order, and "
        "requested confidence or significance level. Return every requested numerical and option slot."
    ),
    "functional_analysis": (
        "Track the ambient space, norm or topology, completeness, boundedness, and quantifier order. "
        "Verify theorem hypotheses explicitly."
    ),
    "linear_regression": (
        "Write the design and response transformations explicitly. Track intercepts, residuals, "
        "variance estimates, and invariance claims separately."
    ),
    "partial_differential_equations": (
        "Classify the PDE, state the domain and boundary/initial data, and verify the proposed solution "
        "by differentiation and substitution."
    ),
    "linear_algebra": (
        "Check dimensions, rank, null spaces, bases, and field assumptions. Derive invariants before "
        "counting or diagonalizing."
    ),
    "operations_research": (
        "Define decision variables, objective, constraints, and feasibility. Prove optimality using "
        "duality, complementary slackness, or an appropriate bound."
    ),
    "mathematical_analysis": (
        "Track domains, endpoints, quantifiers, convergence mode, and interchange of limits, sums, "
        "derivatives, or integrals."
    ),
    "topology": (
        "State the topology and relevant separation, compactness, connectedness, or continuity "
        "definitions. Check both directions of equivalences."
    ),
    "advanced_topics": (
        "Make all definitions and conventions explicit, isolate the decisive theorem, and verify its "
        "hypotheses before applying it."
    ),
    "general": (
        "Translate the statement into explicit mathematical objects, solve from first principles, and "
        "check boundary cases and the requested output format."
    ),
}


def profile_problem(problem: str, metadata: dict[str, Any] | None = None) -> TaskProfile:
    text = str(problem or "")
    lowered = text.lower()
    safe_metadata = metadata or {}
    raw_answer_types = safe_metadata.get("answer_type")
    answer_types = tuple(
        str(item).upper()
        for item in raw_answer_types
        if str(item).strip()
    ) if isinstance(raw_answer_types, (list, tuple)) else ()
    subject = str(safe_metadata.get("subject") or "").strip()
    domain_hint = str(safe_metadata.get("domain") or "").strip()
    domain = domain_hint if domain_hint in _DOMAIN_GUIDANCE else _SUBJECT_ALIASES.get(subject)
    if domain is None:
        searchable = lowered + " " + subject.lower()
        scores = {
            name: sum(searchable.count(keyword) for keyword in keywords)
            for name, keywords in _DOMAIN_KEYWORDS.items()
        }
        domain = max(scores, key=scores.get) if max(scores.values(), default=0) else "general"

    proof = _contains_any(
        lowered,
        ("prove", "with proof", "show that", "disprove", "demonstrate", "证明", "求证", "证伪"),
    )
    explanation = _contains_any(
        lowered,
        ("explain why", "justify", "interpret", "describe why", "解释", "说明原因"),
    )
    choice = bool({"MCS", "MCM"}.intersection(answer_types)) or bool(
        re.search(
            r"\b(which of the following|choose|select|correct statements?|options?\s+[a-e])\b",
            lowered,
        )
    ) or _contains_any(text, ("选择题", "多选", "下列哪", "正确的是"))
    answer_slots = text.count("[ANS]")
    lettered_parts = len(
        re.findall(r"(?:^|\n)\s*(?:\([a-z0-9]+\)|[a-z0-9]+[.)])\s+", lowered)
    )
    multi_part = (
        answer_slots >= 2
        or (lettered_parts >= 2 and not choice)
        or _contains_any(
            lowered,
            (
                "answer each",
                "for each of the following",
                "分别求",
                "多空",
            ),
        )
    )
    approximate = _contains_any(
        lowered,
        (
            "approx",
            "decimal places",
            "significant digits",
            "numerical value",
            "近似",
            "小数",
            "有效数字",
        ),
    )
    exact = _contains_any(lowered, ("exact", "closed form", "精确", "根式", "分数"))
    extremal = _contains_any(
        lowered,
        ("maximum", "minimum", "largest", "smallest", "upper bound", "lower bound", "最大", "最小"),
    )

    if proof:
        task_type = "proof_or_disproof"
    elif choice:
        task_type = "option_selection"
    elif multi_part:
        task_type = "multi_answer"
    elif explanation:
        task_type = "explanation"
    elif extremal:
        task_type = "extremal"
    else:
        task_type = "calculation_or_reasoning"

    if proof:
        answer_form = "a clear conclusion followed by a rigorous proof"
    elif choice:
        answer_form = (
            "one option-label string; concatenate multiple selected labels without separators, e.g. BCE"
            if answer_slots <= 1
            else f"exactly {answer_slots} option labels in placeholder order"
        )
    elif multi_part:
        answer_form = (
            f"exactly {answer_slots} answers in the original slot order"
            if answer_slots >= 2
            else "all requested answers in the original order"
        )
    elif explanation:
        answer_form = "a direct conclusion with the requested explanation"
    elif approximate:
        answer_form = "a numerical value with the requested precision"
    elif exact:
        answer_form = "an exact symbolic expression"
    else:
        answer_form = "the complete requested mathematical object"

    obligations = ["answer exactly what is asked", "preserve the required representation"]
    risks: list[str] = []
    if answer_types:
        obligations.append(
            "follow this per-slot answer-type sequence: " + ", ".join(answer_types)
        )
        if "NV" in answer_types:
            obligations.append(
                "for NV slots obey stated precision; otherwise keep at least eight significant digits "
                "for approximations and leave exact integers unpadded"
            )
        if {"OL", "UOL"}.intersection(answer_types):
            obligations.append("write each OL/UOL slot as a parenthesized list, never a Python list")
        if "MCM" in answer_types:
            obligations.append("write each MCM slot as concatenated option letters without separators")
        if "MCS" in answer_types:
            obligations.append(
                "write each MCS slot as exactly the selected option value shown in the problem; "
                "this may be a word such as no or east rather than a letter"
            )
        if "INT" in answer_types:
            obligations.append("write each INT slot in the interval notation requested by the problem")
    if proof:
        obligations.extend(("verify every theorem hypothesis", "give a complete proof"))
        risks.append("stating the conclusion without proving it")
    if multi_part:
        obligations.extend(("cover every requested slot", "preserve slot order"))
        risks.append("missing or reordered answers")
    if choice:
        obligations.append("evaluate every option independently")
        risks.append("returning a value instead of option labels")
        if answer_slots <= 1:
            obligations.append("concatenate multiple selected labels without commas")
    if explanation:
        obligations.append("include the causal or mathematical justification in the final response")
    if extremal:
        obligations.extend(("prove the bound", "give or verify an attaining construction"))
        risks.append("a bound without attainability")
    if approximate:
        obligations.extend(("state precision and rounding", "retain guard digits"))
        risks.append("premature rounding or wrong convention")
    if exact:
        obligations.append("preserve an exact result")

    function_classification = bool(
        re.search(r"\b(?:find|determine|classify)\s+all\s+(?:functions?|maps?)\b", lowered)
    ) or bool(
        re.search(
            r"\b(?:a|the)\s+function\s+\w+\s*(?::[^.]{0,80})?\s+satisf(?:y|ies)\b",
            lowered,
        )
    ) or bool(
        re.search(r"\bfind\s+all\s+[a-z]\s*(?:∈|\\in|in)\s*", lowered)
    ) or _contains_any(lowered, ("求所有函数", "确定所有函数", "函数满足"))
    structural_score = (
        len(text) > 900
        or text.count("\\") + text.count("$") > 12
        or proof
        or multi_part
        or extremal
        or function_classification
        or _contains_any(
            lowered,
            (
                "for all positive integers",
                "for every positive integer",
                "functional equation",
                "functional inequality",
                "rational coefficients",
                "lowest possible degree",
            ),
        )
    )
    complexity = "high" if structural_score else "medium" if len(text) > 280 else "low"
    return TaskProfile(
        domain=domain,
        task_type=task_type,
        answer_form=answer_form,
        answer_types=answer_types,
        complexity=complexity,
        obligations=tuple(dict.fromkeys(obligations)),
        risks=tuple(dict.fromkeys(risks)),
        strategy_hints=(_DOMAIN_GUIDANCE.get(domain, _DOMAIN_GUIDANCE["general"]),),
    )


def solver_messages(problem: str, profile: TaskProfile, stance: str) -> list[dict[str, str]]:
    roles = {
        "constructive": (
            "Use the standard, most reliable route. Establish the mathematical model and derive the "
            "answer carefully."
        ),
        "skeptical": (
            "Solve independently. Audit quantifiers, conventions, omitted cases, and boundary values. "
            "Try to falsify tempting shortcuts."
        ),
        "structural": (
            "Use a genuinely different representation or theorem. Focus on invariants, definitions, "
            "and an independent check of the decisive step."
        ),
    }
    role = roles.get(stance, roles["structural"])
    system = rf"""You are a rigorous university and olympiad mathematics solver.
{role}

Task profile:
{profile.prompt_block()}

Rules:
1. Reason before committing to an answer. Do not put a candidate answer at the beginning.
2. Keep the entire response below 1500 tokens. By 1200 tokens, stop elaborating and finish the
   derivation so the required final line is always emitted.
3. Satisfy every verification obligation in the profile.
4. For an extremum, prove both the bound and attainability.
5. If the problem contains [ANS] placeholders, return exactly one comma-separated final entry per
   placeholder in original order. Otherwise return the single complete mathematical answer requested.
6. For a single multi-select [ANS], concatenate labels without separators (for example BCE).
7. Keep guard digits for numerical answers; do not round earlier than the requested final precision.
8. For NV slots, obey stated precision. If it is unstated, keep at least eight significant digits
   for approximations; an exact expression is acceptable when no approximation is requested.
9. For OL/UOL slots, use parenthesized lists. For MCS copy the selected option value exactly;
   it may be a word rather than a letter. For MCM concatenate selected labels.
10. For a proof or explanation, include the proof or explanation in the response.
11. Preserve exact expressions in EX slots unless approximation is requested.
12. Do not use \boxed{{}} for intermediate expressions.
13. End with exactly one line: FINAL_ANSWER: \boxed{{complete answer}}."""
    return [{"role": "system", "content": system}, {"role": "user", "content": problem}]


def should_use_python_tool(problem: str, profile: TaskProfile) -> bool:
    lowered = problem.lower()
    if profile.task_type in {"proof_or_disproof", "explanation"}:
        return False
    if _contains_any(
        lowered,
        (
            "for every real",
            "for all real",
            "every x with",
            "for all x",
            "arbitrary real",
            "for every positive integer",
            "for all positive integers",
            "for every integer",
            "for all integers",
            "positive real numbers",
            "real number x",
            "real numbers such that",
        ),
    ):
        return False
    finite_signals = (
        "integers such that", "find all triples", "find all pairs",
        "number of triples", "number of ordered triples", "number of integer solutions",
        "number of real solutions", "how many", "digits", "divisors", "modulo", "congru",
        "iteration", "euler's method", "simpson", "trapezoidal", "approximate",
        "三元组的数量", "实数解的数量", "整数解", "多少个", "迭代", "欧拉法", "辛普森", "近似",
    )
    computational_domain = profile.domain == "numerical_analysis"
    return computational_domain or _contains_any(lowered, finite_signals)


def tool_solver_messages(problem: str, profile: TaskProfile) -> list[dict[str, str]]:
    system = f"""You are the computational route in a mathematical solver ensemble.
Task profile:
{profile.prompt_block()}

Write one finite, exact, auditable Python experiment that computes or checks the requested answer.
Use only sympy, math, itertools, functools, collections, fractions, decimal, and statistics.
For explicitly bounded integer, Boolean, finite-domain linear constraints, the sandbox provides
`assignment, optimum = solve_integer_linear(bounds, constraints, objective, maximize=True)`.
Do not import or call z3 directly. `bounds` is a list of inclusive `(lower, upper)` integer pairs.
Each constraint is `(coefficients, relation, rhs)`, where coefficients is a dict from zero-based
variable index to integer coefficient and relation is one of "<=", "==", ">=". `objective` uses
the same coefficient-dict format. For example, maximizing `x + y` for Boolean x,y with `x+y<=1`
uses `bounds=[(0,1),(0,1)]`, `constraints=[({{0:1,1:1}},"<=",1)]`, and
`objective={{0:1,1:1}}`. For local sequence constraints, one exact memoized dynamic program is also
acceptable.
Verify the returned assignment against every original bound and constraint with assertions. For
counting or uniqueness questions, enumerate all relevant solutions rather than returning one model.
Choose exactly one complete algorithm. Do not include abandoned approaches, alternative
implementations, exploratory prints, or undefined intermediate names.
Do not access files, environment variables, processes, or networks.
Never call exit or quit; use assertions to reject impossible states.
Use exact arithmetic when possible and justify finite search bounds in a code comment.
Independently verify every computed slot against the original equations or constraints with assertions
before printing; merely obtaining a value is not verification.
Keep the program below 180 lines.
Your entire response must be exactly one executable Python code block.
The last executable statement must be a print call of the form
print("FINAL_ANSWER:", answer). A bare `FINAL_ANSWER: expression` line is invalid Python output.
Print multiple placeholder values as one
comma-separated string and never with quotes around individual values. Format NV slots using the
requested precision (or at least eight significant digits if unstated), OL/UOL slots as parenthesized
lists, MCS as the exact selected option value, and MCM as concatenated labels."""
    return [{"role": "system", "content": system}, {"role": "user", "content": problem}]


def adjudicator_messages(
    problem: str,
    profile: TaskProfile,
    candidates: list[dict[str, Any]],
) -> list[dict[str, str]]:
    candidate_blocks = []
    for index, candidate in enumerate(candidates, 1):
        candidate_blocks.append(
            f"Candidate {index} ({candidate.get('route', 'unknown')}):\n"
            f"{response_digest(str(candidate.get('response') or ''))}\n"
            f"Executable evidence: {json.dumps(candidate.get('evidence') or {}, ensure_ascii=False)}"
        )
    system = f"""You are the final mathematical adjudicator.

Task profile:
{profile.prompt_block()}

The candidates may agree for the same wrong reason. Recompute the decisive step rather than voting.
Prefer an answer supported by a valid derivation or executable evidence, but remember that a successful
finite experiment proves only what it actually checked. Enforce every output slot and every obligation.
Keep the entire audit below 1500 tokens and reserve space for the final line. Do not use
\\boxed{{}} for intermediate expressions.
For proofs and explanations, provide a self-contained final argument.
End with exactly one line: FINAL_ANSWER: \\boxed{{complete answer}}."""
    expected_slots = problem.count("[ANS]")
    slot_contract = (
        f"Return exactly {expected_slots} comma-separated entries in the original placeholder order."
        if expected_slots > 1
        else "Return exactly one complete answer."
    )
    type_contract = (
        " Slot types in order: " + ", ".join(profile.answer_types) + "."
        if profile.answer_types
        else ""
    )
    user = (
        f"Problem:\n{problem}\n\n"
        + "\n\n".join(candidate_blocks)
        + "\n\nFINAL RESPONSE CONTRACT:\n"
        + slot_contract
        + type_contract
        + "\nEnd with exactly one line: FINAL_ANSWER: \\boxed{complete answer}."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def continuation_messages(problem: str, response: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Do not restart or extend the derivation. Read the supplied response tail, identify "
                "the solver's best supported conclusion, and return exactly one line with no other "
                "text: FINAL_ANSWER: \\boxed{complete answer}."
            ),
        },
        {
            "role": "user",
            "content": f"Problem:\n{problem}\n\nResponse tail:\n{response[-8000:]}",
        },
    ]


def recovery_messages(
    problem: str,
    candidates: list[dict[str, Any]],
) -> list[dict[str, str]]:
    tails = "\n\n".join(
        f"{candidate.get('route', 'unknown')} response tail:\n"
        f"{str(candidate.get('response') or '')[-6000:]}"
        for candidate in candidates
        if candidate.get("response")
    )
    return [
        {
            "role": "system",
            "content": (
                "Act only as an answer recovery step. Do not restart, extend, explain, or audit the "
                "derivations. Infer the best-supported conclusion already reached in the supplied "
                "response tails and return exactly one line with no other text: "
                "FINAL_ANSWER: \\boxed{complete answer}. If the tails disagree, prefer a conclusion "
                "supported by an explicit completed computation or theorem application."
            ),
        },
        {
            "role": "user",
            "content": f"Problem:\n{problem}\n\n{tails}",
        },
    ]


def response_digest(response: str, limit: int = 3500) -> str:
    text = str(response or "").strip()
    if not text:
        return "(unavailable)"
    answer = extract_final_answer(text) or extract_answer(text)
    if len(text) <= limit:
        return text
    tail_size = limit - 500
    return f"Extracted answer: {answer or '(none)'}\n...[earlier reasoning omitted]...\n{text[-tail_size:]}"


def extract_checks(response: str) -> list[dict[str, Any]]:
    marker = "CHECKS_JSON:"
    start = response.rfind(marker)
    if start < 0:
        return []
    tail = response[start + len(marker):].lstrip()
    try:
        value, _ = json.JSONDecoder().raw_decode(tail)
    except (json.JSONDecodeError, TypeError):
        return []
    checks = value.get("checks") if isinstance(value, dict) else None
    return [item for item in checks[:8] if isinstance(item, dict)] if isinstance(checks, list) else []


def evaluate_response(response: str) -> dict[str, Any]:
    checks = extract_checks(response)
    if not checks:
        return {"status": "unknown", "summary": "no executable checks", "checks": []}
    try:
        from tool_harness import run_checks
    except Exception as exc:
        return {
            "status": "unknown",
            "summary": f"tool harness unavailable: {type(exc).__name__}",
            "checks": [],
        }
    return run_checks(checks)


def extract_final_answer(response: str) -> str | None:
    text = str(response or "").strip()
    if not text:
        return None
    matches = list(re.finditer(r"FINAL_ANSWER\s*[:：]\s*", text, flags=re.IGNORECASE))
    if matches:
        answer = extract_answer(text)
        if answer:
            return answer
        tail = text[matches[-1].end():].strip()
        first_line = tail.splitlines()[0].strip() if tail else ""
        return first_line[:500].strip() or None

    candidate = _extract_initial_candidate(text)
    if candidate:
        return candidate
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and lines[-1].startswith((r"\boxed{", r"\fbox{")):
        return extract_answer(lines[-1])
    return _extract_trailing_boxed(text)


def _extract_initial_candidate(text: str) -> str | None:
    match = re.match(r"\s*CANDIDATE\s*[:：]\s*(.+)", text, flags=re.IGNORECASE)
    if not match:
        return None
    return extract_answer(match.group(0))


def _extract_trailing_boxed(text: str) -> str | None:
    start = max(text.rfind(r"\boxed{"), text.rfind(r"\fbox{"))
    if start < 0:
        return None
    opening = text.find("{", start)
    depth = 1
    for index in range(opening + 1, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                trailing = text[index + 1:]
                if not re.fullmatch(r"[\s$\\\[\]().,;:。]*", trailing):
                    return None
                return text[opening + 1:index].strip() or None
    return None


def normalize_tool_answer(
    answer: str | None,
    answer_types: tuple[str, ...] = (),
) -> str | None:
    text = str(answer or "").strip()
    if not text:
        return None
    try:
        value = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return text
    if isinstance(value, tuple) and answer_types and len(value) == len(answer_types):
        parts = []
        for item, answer_type in zip(value, answer_types):
            if answer_type in {"OL", "UOL"} and isinstance(item, (list, tuple)):
                parts.append("(" + ", ".join(str(element) for element in item) + ")")
            else:
                parts.append(str(item))
        return ", ".join(parts)
    if isinstance(value, list) and len(answer_types) == 1 and answer_types[0] in {"OL", "UOL"}:
        return "(" + ", ".join(str(item) for item in value) + ")"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return text


def answer_has_all_slots(problem: str, answer: str | None) -> bool:
    if canonical_answer(answer) in {
        "answer",
        "completeanswer",
        "completefinalanswer",
        "finalanswer",
    }:
        return False
    expected = str(problem or "").count("[ANS]")
    if not answer or expected <= 1:
        return bool(answer)
    return len(split_answer_slots(answer)) == expected


def split_answer_slots(answer: str | None) -> list[str]:
    if not answer:
        return []
    depth = 0
    start = 0
    parts: list[str] = []
    escaped = False
    text = str(answer)
    for index, char in enumerate(text):
        if escaped:
            if char in "([{":
                depth += 1
            elif char in ")]}":
                depth = max(0, depth - 1)
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif char in ",;" and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return parts


def canonical_answer(answer: str | None) -> str:
    if not answer:
        return ""
    text = str(answer).lower().strip().strip("$")
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = text.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = text.replace(r"\,", "").replace(r"\!", "").replace(r"\;", "")
    text = re.sub(r"\^\{([^{}]+)\}", r"^\1", text)
    text = re.sub(r"\s+", "", text)
    return text.rstrip(".,;")


def select_consensus(
    candidates: list[dict[str, Any]],
) -> tuple[str | None, str | None, int]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        answer = candidate.get("answer")
        key = canonical_answer(answer)
        if key:
            groups.setdefault(key, []).append(candidate)
    if not groups:
        return None, None, 0
    group = max(groups.values(), key=len)
    if len(group) < 2:
        return None, None, len(group)
    representative = max(
        group,
        key=lambda item: (
            item.get("route") != "python",
            bool(item.get("complete")),
            len(str(item.get("response") or "")),
        ),
    )
    return representative.get("answer"), representative.get("response"), len(group)


def select_slotwise_consensus(
    problem: str,
    candidates: list[dict[str, Any]],
) -> tuple[str | None, int]:
    expected = str(problem or "").count("[ANS]")
    if expected <= 1:
        return None, 0
    rows = [
        split_answer_slots(candidate.get("answer"))
        for candidate in candidates
        if candidate.get("answer")
    ]
    rows = [row for row in rows if len(row) == expected]
    if len(rows) < 2:
        return None, 0

    selected: list[str] = []
    weakest_vote = len(rows)
    for index in range(expected):
        groups: dict[str, list[str]] = {}
        for row in rows:
            groups.setdefault(canonical_answer(row[index]), []).append(row[index])
        group = max(groups.values(), key=len)
        if len(group) < 2:
            return None, 0
        selected.append(max(group, key=len))
        weakest_vote = min(weakest_vote, len(group))
    return ", ".join(selected), weakest_vote


def choose_fallback(
    candidates: list[dict[str, Any]],
    allow_isolated_tool: bool = True,
) -> tuple[str | None, str | None, str]:
    for candidate in candidates:
        if (
            allow_isolated_tool
            and candidate.get("answer")
            and candidate.get("evidence", {}).get("status") == "pass"
        ):
            return candidate["answer"], candidate.get("response"), "executable_evidence"
    for preferred in ("structural", "constructive", "skeptical", "python"):
        for candidate in candidates:
            if candidate.get("route") == preferred and candidate.get("answer"):
                return candidate["answer"], candidate.get("response"), f"{preferred}_fallback"
    return None, None, "no_candidate"


def deterministic_selection(
    profile: TaskProfile,
    selected_answer: str | None,
    selected_response: str | None,
) -> tuple[str | None, str | None]:
    _ = profile
    if (
        profile.task_type == "proof_or_disproof"
        and canonical_answer(selected_answer) in {"true", "false", "yes", "no"}
    ):
        conclusion = extract_answer(selected_response or "")
        if conclusion and canonical_answer(conclusion) not in {"true", "false", "yes", "no"}:
            return conclusion, "proof_conclusion_preserved"
    return None, None


def format_final_response(
    profile: TaskProfile,
    answer: str | None,
    reasoning: str | None,
) -> str:
    _ = profile
    boxed = rf"\boxed{{{answer}}}" if answer else r"\boxed{\text{unable to determine}}"
    text = str(reasoning or "").strip()
    if not text:
        return boxed
    text = re.sub(r"(?im)^\s*CANDIDATE\s*:[^\n]*\n?", "", text).strip()
    text = re.sub(r"(?im)^\s*FINAL_ANSWER\s*[:：][^\n]*\n?", "", text).strip()
    if len(text) > 17000:
        text = (
            text[:12500].rstrip()
            + "\n\n[Middle details omitted for output length.]\n\n"
            + text[-3500:].lstrip()
        )
    return text.rstrip() + f"\n\nFINAL_ANSWER: {boxed}"


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)
