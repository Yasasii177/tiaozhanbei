"""Competition entry point for the reference-aligned reasoning ensemble."""

from __future__ import annotations

import time
from typing import Any

from reasoning_harness import (
    adjudicator_messages,
    answer_has_all_slots,
    canonical_answer,
    choose_fallback,
    continuation_messages,
    deterministic_selection,
    evaluate_response,
    extract_final_answer,
    format_final_response,
    normalize_tool_answer,
    profile_problem,
    recovery_messages,
    select_consensus,
    select_slotwise_consensus,
    should_use_python_tool,
    solver_messages,
    tool_solver_messages,
)
from sandbox_tool import execute_python


class ReasoningAgent:
    """Run independent routes, vote on complete answers, and resolve disagreements."""

    def __init__(self, client: Any, *args: Any, **kwargs: Any) -> None:
        _ = args
        self.client = client
        self.solve_max_tokens = int(kwargs.get("solve_max_tokens", 131072))
        self.review_max_tokens = int(kwargs.get("review_max_tokens", 16384))
        self.max_model_calls = int(kwargs.get("max_model_calls", 4))
        self.slow_route_ms = int(kwargs.get("slow_route_ms", 180_000))
        self.supports_thinking = bool(
            kwargs.get("supports_thinking", hasattr(client, "thinking_mode"))
        )
        self.use_thinking = bool(kwargs.get("use_thinking", True))
        if min(self.solve_max_tokens, self.review_max_tokens) <= 0:
            raise ValueError("token limits must be positive")
        if self.slow_route_ms < 0:
            raise ValueError("slow_route_ms must be non-negative")
        if not 1 <= self.max_model_calls <= 4:
            raise ValueError("max_model_calls must be between 1 and 4")

    def _invoke(
        self,
        messages: list[dict[str, str]],
        stage: str,
        max_tokens: int,
        thinking: bool,
        temperature: float,
        call_index: int,
    ) -> tuple[str, dict[str, Any]]:
        request: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.supports_thinking:
            request["thinking_override"] = thinking

        started = time.monotonic()
        try:
            response = self.client.chat(**request)
            if not isinstance(response, str) or not response.strip():
                raise ValueError("API returned an empty response")
            response = response.strip()
            event = {
                "stage": "model_call",
                "name": stage,
                "call_index": call_index,
                "thinking": thinking if self.supports_thinking else None,
                "status": "completed",
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "response_chars": len(response),
                "complete_answer": bool(extract_final_answer(response)),
                "response_truncated": bool(
                    getattr(self.client, "last_response_truncated", False)
                ),
            }
        except Exception as exc:
            response = ""
            event = {
                "stage": "model_call",
                "name": stage,
                "call_index": call_index,
                "thinking": thinking if self.supports_thinking else None,
                "status": "error",
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }

        return response, event

    def solve(self, problem: str, metadata: dict) -> dict:
        started = time.monotonic()
        safe_metadata = metadata if isinstance(metadata, dict) else {}
        profile = profile_problem(problem, safe_metadata)

        trace: list[dict[str, Any]] = [
            {
                "stage": "profile",
                "status": "completed",
                "domain": profile.domain,
                "task_type": profile.task_type,
                "answer_form": profile.answer_form,
                "complexity": profile.complexity,
                "obligations": list(profile.obligations),
                "problem_idx": safe_metadata.get("idx"),
            }
        ]
        candidates: list[dict[str, Any]] = []
        use_python = self.max_model_calls >= 3 and should_use_python_tool(problem, profile)
        route_specs = [
            ("constructive", 0.2, False),
            ("skeptical", 0.5, False),
        ][: min(2, self.max_model_calls)]

        def solve_route(
            route: str,
            temperature: float,
            thinking: bool,
            call_index: int,
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            response, event = self._invoke(
                solver_messages(problem, profile, route),
                f"{route}_solve",
                self.solve_max_tokens,
                thinking,
                temperature,
                call_index,
            )
            evidence = evaluate_response(response)
            answer = extract_final_answer(response)
            if not answer_has_all_slots(problem, answer):
                answer = None
            return (
                {
                    "route": route,
                    "response": response,
                    "answer": answer,
                    "complete": bool(answer),
                    "evidence": evidence,
                    "truncated": bool(event.get("response_truncated")),
                },
                event,
            )

        for index, (route, temperature, thinking) in enumerate(route_specs, 1):
            candidate, event = solve_route(route, temperature, thinking, index)
            trace.append(event)
            candidates.append(candidate)
            if (
                index == 1
                and profile.complexity == "high"
                and candidate["answer"]
                and len(candidate["response"]) >= 200
                and int(event.get("elapsed_ms", 0)) >= self.slow_route_ms
            ):
                trace.append(
                    {
                        "stage": "routing",
                        "status": "slow_complete_route",
                        "action": "reserve_budget_for_adjudication",
                    }
                )
                break

        calls = len(candidates)
        if calls < self.max_model_calls and not any(
            candidate["answer"] for candidate in candidates
        ):
            unfinished = [
                candidate
                for candidate in candidates
                if candidate["response"]
                and not candidate.get("truncated")
                and extract_final_answer(candidate["response"]) is None
            ]
            if unfinished:
                target = next(
                    (
                        candidate
                        for candidate in unfinished
                        if candidate["route"] == "constructive"
                    ),
                    max(unfinished, key=lambda item: len(item["response"])),
                )
                calls += 1
                trace.append(
                    {
                        "stage": "completion_check",
                        "name": target["route"],
                        "status": "missing_final_answer",
                    }
                )
                continuation, event = self._invoke(
                    continuation_messages(problem, target["response"]),
                    f"{target['route']}_continuation",
                    self.review_max_tokens,
                    False,
                    0.0,
                    calls,
                )
                trace.append(event)
                if continuation:
                    target["response"] += "\n" + continuation
                    target["evidence"] = evaluate_response(target["response"])
                    target["answer"] = extract_final_answer(continuation)
                    if not answer_has_all_slots(problem, target["answer"]):
                        target["answer"] = None
                    target["complete"] = bool(target["answer"])

        initial_answer, _, _ = select_consensus(candidates)
        detailed_single_candidate = [
            candidate
            for candidate in candidates
            if candidate["answer"] and len(candidate["response"]) >= 200
        ]
        all_initial_routes_truncated = bool(candidates) and all(
            candidate.get("truncated") and not candidate["answer"]
            for candidate in candidates
        )
        needs_specialist = (
            calls < self.max_model_calls
            and not all_initial_routes_truncated
            and not initial_answer
            and not (
                not use_python
                and (
                    len(detailed_single_candidate) == 1
                    or (
                        profile.complexity == "high"
                        and len(detailed_single_candidate) >= 2
                    )
                )
            )
        )
        if needs_specialist and use_python:
            calls += 1
            response, event = self._invoke(
                tool_solver_messages(problem, profile),
                "python_investigation",
                self.review_max_tokens,
                False,
                0.0,
                calls,
            )
            trace.append(event)
            evidence = execute_python(response)
            output = str(evidence.get("output") or "")
            combined = response + ("\n\nEXECUTION_OUTPUT:\n" + output if output else "")
            tool_answer = (
                normalize_tool_answer(extract_final_answer(output), profile.answer_types)
                if evidence.get("status") == "pass"
                else None
            )
            if not answer_has_all_slots(problem, tool_answer):
                tool_answer = None

            candidates.append(
                {
                    "route": "python",
                    "response": combined,
                    "answer": tool_answer,
                    "complete": bool(tool_answer),
                    "evidence": evidence,
                }
            )
            trace.append(
                {
                    "stage": "tool_call",
                    "name": "restricted_python",
                    "status": evidence.get("status", "unknown"),
                    "summary": str(evidence.get("summary", ""))[:1000],
                    "duration_ms": evidence.get("duration_ms"),
                    "output_chars": len(output),
                }
            )
        elif needs_specialist:
            calls += 1
            candidate, event = solve_route(
                "structural",
                0.3,
                self.use_thinking,
                calls,
            )
            trace.append(event)
            candidates.append(candidate)

        for candidate in candidates:
            trace.append(
                {
                    "stage": "candidate",
                    "source": candidate["route"],
                    "status": "available" if candidate["answer"] else "incomplete",
                    "deterministic_status": candidate["evidence"].get("status", "unknown"),
                }
            )

        selected, selected_response, consensus_size = select_consensus(candidates)
        selection_reason = "route_consensus" if selected else "no_consensus"
        if not selected:
            selected, consensus_size = select_slotwise_consensus(problem, candidates)
            if selected:
                selected_response = None
                selection_reason = "slotwise_consensus"
        python_candidate = next(
            (
                candidate
                for candidate in candidates
                if candidate["route"] == "python"
                and candidate["answer"]
                and candidate["evidence"].get("status") == "pass"
            ),
            None,
        )
        natural_answers = [
            candidate["answer"]
            for candidate in candidates
            if candidate["route"] != "python" and candidate["answer"]
        ]
        complete_natural_candidates = [
            candidate
            for candidate in candidates
            if candidate["route"] != "python"
            and candidate["answer"]
            and not candidate.get("truncated")
        ]
        tool_conflict = False
        if python_candidate and natural_answers:
            tool_key = canonical_answer(python_candidate["answer"])
            tool_conflict = (
                canonical_answer(selected) != tool_key
                if selected
                else all(canonical_answer(answer) != tool_key for answer in natural_answers)
            )
        if selected:
            trace.append(
                {
                    "stage": "vote",
                    "status": "consensus",
                    "votes": consensus_size,
                }
            )

        if tool_conflict:
            trace.append(
                {
                    "stage": "vote",
                    "status": "executable_evidence_conflict",
                }
            )
            selected = None
            selected_response = None
            selection_reason = "tool_conflict"

        if not selected and python_candidate and not natural_answers:
            selected = python_candidate["answer"]
            selected_response = python_candidate["response"]
            selection_reason = "executable_evidence"

        audit_high_complexity_consensus = bool(
            selected
            and selection_reason == "route_consensus"
            and profile.complexity == "high"
            and calls < self.max_model_calls
        )
        if (not selected or audit_high_complexity_consensus) and calls < self.max_model_calls:
            calls += 1
            recover_only = (
                not selected
                and not complete_natural_candidates
                and not python_candidate
            )
            arbiter_response, event = self._invoke(
                (
                    recovery_messages(problem, candidates)
                    if recover_only
                    else adjudicator_messages(problem, profile, candidates)
                ),
                "answer_recovery" if recover_only else "disagreement_adjudication",
                self.review_max_tokens,
                not recover_only
                and self.use_thinking
                and bool(complete_natural_candidates)
                and (
                    profile.complexity == "high"
                    or tool_conflict
                    or audit_high_complexity_consensus
                ),
                0.1,
                calls,
            )
            trace.append(event)
            arbiter_answer = extract_final_answer(arbiter_response)
            if (
                event.get("response_truncated")
                or not answer_has_all_slots(problem, arbiter_answer)
            ):
                arbiter_answer = None
            if (
                not arbiter_answer
                and arbiter_response
                and not event.get("response_truncated")
                and calls < self.max_model_calls
            ):
                calls += 1
                finalizer_response, finalizer_event = self._invoke(
                    continuation_messages(problem, arbiter_response),
                    "adjudication_finalizer",
                    self.review_max_tokens,
                    False,
                    0.0,
                    calls,
                )
                trace.append(finalizer_event)
                arbiter_answer = extract_final_answer(finalizer_response)
                if (
                    finalizer_event.get("response_truncated")
                    or not answer_has_all_slots(problem, arbiter_answer)
                ):
                    arbiter_answer = None
                elif arbiter_answer:
                    arbiter_response += "\n" + finalizer_response
            if arbiter_answer:
                selected = arbiter_answer
                selected_response = arbiter_response
                selection_reason = (
                    "answer_recovery" if recover_only else "disagreement_adjudication"
                )

        if not selected:
            selected, selected_response, selection_reason = choose_fallback(
                candidates,
                allow_isolated_tool=not tool_conflict or len(natural_answers) <= 1,
            )

        deterministic_answer, deterministic_reason = deterministic_selection(
            profile,
            selected,
            selected_response,
        )
        if deterministic_answer:
            selected = deterministic_answer
            selection_reason = deterministic_reason or "deterministic_selection"

        output = format_final_response(profile, selected, selected_response)
        trace.append(
            {
                "stage": "finalize",
                "status": "completed",
                "selected_by": selection_reason,
                "model_calls": calls,
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "answer_available": bool(selected),
            }
        )
        return {
            "final_response": output,
            "trace": trace,
            "route": profile.task_type,
            "domain": profile.domain,
            "model_calls": calls,
            "validation_status": (
                "consensus"
                if selection_reason in {"route_consensus", "slotwise_consensus"}
                else "adjudicated"
                if selection_reason in {"disagreement_adjudication", "answer_recovery"}
                else "verified"
                if selection_reason == "executable_evidence"
                else "unverified"
            ),
        }
