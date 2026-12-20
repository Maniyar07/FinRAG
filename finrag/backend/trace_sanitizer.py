from __future__ import annotations

import math
import re
from pathlib import PurePosixPath
from typing import Any

from backend.errors import REQUEST_ID_RE


def _clean_text(value: object, *, max_length: int = 1_000) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text[:max_length] if text else None


def _safe_filename(value: object) -> str | None:
    text = _clean_text(value, max_length=500)
    if text is None:
        return None
    return PurePosixPath(text.replace("\\", "/")).name


def _safe_float(value: object, *, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, parsed) if math.isfinite(parsed) else default


def _safe_str_list(value: object, *, max_items: int, max_length: int | None = None) -> list[str]:
    if not isinstance(value, list):
        return []
    items = [str(item) for item in value[:max_items]]
    return [item[:max_length] for item in items] if max_length is not None else items


def _trace_scope(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    return {
        "tickers": [str(item) for item in value.get("tickers", [])[:12]],
        "years": [str(item) for item in value.get("years", [])[:12]],
        "doc_type": _clean_text(value.get("doc_type"), max_length=32),
        "required_doc_types": [
            str(item) for item in value.get("required_doc_types", [])[:2]
        ],
        "requested_groups": [
            [str(part) for part in group[:2]]
            for group in value.get("requested_groups", [])[:24]
            if isinstance(group, (list, tuple))
        ],
    }


def _sanitize_trace(trace: object) -> dict[str, Any]:
    """Whitelist bounded tool diagnostics; omit retrieved context and model reasoning."""
    if not isinstance(trace, dict):
        return {}
    sanitized: dict[str, Any] = {}
    cache = trace.get("answer_cache")
    if isinstance(cache, dict):
        sanitized["answer_cache"] = {
            "hit": bool(cache.get("hit")),
            "source_trace_id": _clean_text(cache.get("source_trace_id"), max_length=64),
        }
    for key in ("request_id", "trace_id", "index_version"):
        value = trace.get(key)
        valid_value = isinstance(value, str) and (
            REQUEST_ID_RE.fullmatch(value)
            if key != "index_version"
            else re.fullmatch(r"[A-Za-z0-9._-]{1,64}", value)
        )
        if valid_value:
            sanitized[key] = value
    pipeline = trace.get("retrieval_pipeline")
    if isinstance(pipeline, list):
        sanitized["retrieval_pipeline"] = [str(item)[:80] for item in pipeline[:12]]

    reranker = trace.get("reranker")
    if isinstance(reranker, dict):
        sanitized["reranker"] = {
            "configured": bool(reranker.get("configured")),
            "provider": _clean_text(reranker.get("provider"), max_length=40),
            "model": _clean_text(reranker.get("model"), max_length=120),
        }

    understanding = trace.get("understanding")
    if isinstance(understanding, dict):
        sanitized["understanding"] = {
            "tickers": [str(item) for item in understanding.get("tickers", [])[:12]],
            "source_years": [
                str(item) for item in understanding.get("source_years", [])[:12]
            ],
            "reference_years": [
                str(item) for item in understanding.get("reference_years", [])[:12]
            ],
            "requested_doc_types": [
                str(item) for item in understanding.get("requested_doc_types", [])[:2]
            ],
            "generic_followup": bool(understanding.get("generic_followup")),
            "semantic_fallback_used": bool(
                understanding.get("semantic_fallback_used")
            ),
            "ambiguous_fields": [
                str(item)[:80]
                for item in understanding.get("ambiguous_fields", [])[:8]
            ],
            "query_expansions": [
                str(item)[:100]
                for item in understanding.get("query_expansions", [])[:3]
            ],
        }

    semantic = trace.get("semantic_fallback")
    if isinstance(semantic, dict):
        sanitized["semantic_fallback"] = {
            "configured": bool(semantic.get("configured")),
            "used": bool(semantic.get("used")),
            "reason": _clean_text(semantic.get("reason"), max_length=80),
            "candidate_tickers": [
                str(item)[:16] for item in semantic.get("candidate_tickers", [])[:3]
            ],
            "unsupported_companies": [
                str(item)[:80]
                for item in semantic.get("unsupported_companies", [])[:4]
            ],
            "accepted_fields": [
                str(item)[:80] for item in semantic.get("accepted_fields", [])[:8]
            ],
            "ambiguous_fields": [
                str(item)[:80] for item in semantic.get("ambiguous_fields", [])[:8]
            ],
            "query_expansions": [
                str(item)[:100] for item in semantic.get("query_expansions", [])[:3]
            ],
            "latency_ms": _safe_float(semantic.get("latency_ms", 0.0)),
            "error_type": _clean_text(semantic.get("error_type"), max_length=80),
        }

    clarification = trace.get("clarification")
    if isinstance(clarification, dict):
        sanitized["clarification"] = {
            "pending_received": bool(clarification.get("pending_received")),
            "reply_applied": bool(clarification.get("reply_applied")),
            "pending_returned": bool(clarification.get("pending_returned")),
            "candidate_tickers": [
                str(item)[:16]
                for item in clarification.get("candidate_tickers", [])[:3]
            ],
            "missing_fields": [
                str(item)[:80]
                for item in clarification.get("missing_fields", [])[:4]
            ],
        }

    for key in ("ui_scope", "previous_scope", "resolved_scope"):
        scope = _trace_scope(trace.get(key))
        if scope is not None:
            sanitized[key] = scope

    inherited = trace.get("inherited_fields")
    if isinstance(inherited, list):
        sanitized["inherited_fields"] = [str(item)[:80] for item in inherited[:8]]

    plan = trace.get("request_plan")
    if isinstance(plan, dict):
        sanitized["request_plan"] = {
            "requirements": [
                {
                    **{
                        key: _clean_text(item.get(key), max_length=240)
                        for key in (
                            "requirement_id",
                            "ticker",
                            "source_year",
                            "doc_type",
                            "reported_period",
                            "metric",
                            "kind",
                        )
                    },
                    "qualifiers": [
                        str(value)[:80] for value in item.get("qualifiers", [])[:12]
                    ],
                }
                for item in plan.get("requirements", [])[:40]
                if isinstance(item, dict)
            ],
            "calculations": [
                {
                    "operation": _clean_text(item.get("operation"), max_length=80),
                    "input_requirement_ids": [
                        str(value)[:80]
                        for value in item.get("input_requirement_ids", [])[:20]
                    ],
                    "periods": item.get("periods"),
                }
                for item in plan.get("calculations", [])[:20]
                if isinstance(item, dict)
            ],
        }

    answer_validation = trace.get("answer_validation")
    if isinstance(answer_validation, dict):
        sanitized["answer_validation"] = {
            "checked": bool(answer_validation.get("checked")),
            "valid": bool(answer_validation.get("valid")),
            "reason": _clean_text(answer_validation.get("reason"), max_length=100),
            "attempts": answer_validation.get("attempts"),
            "missing_requirement_ids": [
                str(item)[:80]
                for item in answer_validation.get("missing_requirement_ids", [])[:40]
            ],
            "cited_source_ids": [
                str(item)[:32]
                for item in answer_validation.get("cited_source_ids", [])[:24]
            ],
            "missing_groups": [
                [str(part)[:40] for part in group[:3]]
                for group in answer_validation.get("missing_groups", [])[:12]
                if isinstance(group, (list, tuple))
            ],
            "missing_calculation_source_ids": [
                str(item)[:32]
                for item in answer_validation.get(
                    "missing_calculation_source_ids", []
                )[:24]
            ],
        }

    citation_repair = trace.get("citation_repair")
    if isinstance(citation_repair, dict):
        sanitized["citation_repair"] = {
            "attempted": bool(citation_repair.get("attempted")),
            "succeeded": bool(citation_repair.get("succeeded")),
        }
    answer_recovery = trace.get("answer_recovery")
    if isinstance(answer_recovery, dict):
        sanitized["answer_recovery"] = {
            "reason": _clean_text(answer_recovery.get("reason"), max_length=80),
            "used_partial_evidence": bool(
                answer_recovery.get("used_partial_evidence")
            ),
        }

    agent = trace.get("agent")
    if isinstance(agent, dict):
        agent_view: dict[str, Any] = {
            "name": _clean_text(agent.get("name"), max_length=80),
            "backend": _clean_text(agent.get("backend"), max_length=40),
            "selected": bool(agent.get("selected")),
            "status": _clean_text(agent.get("status"), max_length=40),
            "route": _clean_text(agent.get("route"), max_length=80),
            "tools": [str(item)[:80] for item in agent.get("tools", [])[:6]],
            "tool_calls": [str(item)[:80] for item in agent.get("tool_calls", [])[:24]],
        }
        call_details = []
        for call in agent.get("tool_call_details", [])[:24]:
            if not isinstance(call, dict):
                continue
            arguments = (
                call.get("arguments")
                if isinstance(call.get("arguments"), dict)
                else {}
            )
            safe_arguments: dict[str, Any] = {}
            for key in (
                "ticker",
                "filing_year",
                "doc_type",
                "query",
                "statement_type",
                "fact_id_1",
                "fact_id_2",
                "fact_ids",
                "operation",
                "periods",
                "decimal_places",
            ):
                value = arguments.get(key)
                if isinstance(value, str):
                    safe_arguments[key] = _clean_text(value, max_length=240)
                elif isinstance(value, (int, float, bool)):
                    safe_arguments[key] = value
                elif isinstance(value, list):
                    safe_arguments[key] = [str(item)[:100] for item in value[:20]]
            call_details.append(
                {
                    "id": _clean_text(call.get("id"), max_length=80),
                    "name": _clean_text(call.get("name"), max_length=80),
                    "arguments": safe_arguments,
                }
            )
        agent_view["tool_call_details"] = call_details

        result_views = []
        for result in agent.get("tool_results", [])[:24]:
            if not isinstance(result, dict):
                continue
            view: dict[str, Any] = {
                key: result.get(key)
                for key in (
                    "source_count",
                    "context_chars",
                    "validated_fact_count",
                    "rejected_fact_count",
                )
                if isinstance(result.get(key), int)
                and not isinstance(result.get(key), bool)
            }
            view.update(
                {
                    "name": _clean_text(result.get("name"), max_length=80),
                    "status": _clean_text(result.get("status"), max_length=40),
                    "tool_call_id": _clean_text(
                        result.get("tool_call_id"), max_length=80
                    ),
                    "source_ids": [
                        str(item)[:32] for item in result.get("source_ids", [])[:24]
                    ],
                }
            )
            for key in (
                "already_retrieved",
                "context_budget_exhausted",
                "action_budget_exhausted",
                "recovery_attempted",
                "recovery_exhausted",
                "answer_validated",
                "resolved_in_final_answer",
            ):
                if key in result:
                    view[key] = bool(result.get(key))
            for key in (
                "ticker",
                "filing_year",
                "doc_type",
                "statement_type",
                "statement_id",
            ):
                if result.get(key) is not None:
                    view[key] = _clean_text(result[key], max_length=40)
            coverage = result.get("coverage")
            if isinstance(coverage, dict):
                view["coverage"] = {
                    key: _safe_str_list(coverage.get(key), max_items=40, max_length=80)
                    for key in ("covered_requirement_ids", "missing_requirement_ids")
                }
            completeness = result.get("statement_completeness")
            if isinstance(completeness, dict):
                view["statement_completeness"] = {
                    key: completeness[key]
                    for key in (
                        "complete",
                        "truncated",
                        "source_rows",
                        "returned_rows",
                        "rows",
                        "scope",
                    )
                    if isinstance(completeness.get(key), (str, int, bool))
                }
                view["statement_completeness"]["period_columns"] = _safe_str_list(
                    completeness.get("period_columns"), max_items=12, max_length=16
                )
            if isinstance(result.get("scope_adjustment"), dict):
                view["scope_adjustment"] = {
                    key: _clean_text(value, max_length=40)
                    for key, value in result["scope_adjustment"].items()
                    if key in {"requested_source_year", "locked_source_year"}
                }
            facts = []
            for fact in result.get("validated_facts", [])[:12]:
                if not isinstance(fact, dict):
                    continue
                facts.append(
                    {
                        key: _clean_text(fact.get(key), max_length=180)
                        for key in (
                            "fact_id",
                            "ticker",
                            "metric",
                            "period",
                            "raw_value",
                            "normalized_unit",
                            "currency",
                            "scale",
                            "source_id",
                        )
                        if fact.get(key) is not None
                    }
                )
            view["validated_facts"] = facts
            if result.get("error"):
                view["error"] = _clean_text(result.get("error"), max_length=240)
                view["error_code"] = _clean_text(
                    result.get("error_code"), max_length=80
                )
                view["retryable"] = bool(result.get("retryable"))
                view["resolved_in_final_answer"] = bool(
                    result.get("resolved_in_final_answer")
                )
            result_views.append(view)
        agent_view["tool_results"] = result_views

        calculator_views = []
        for result in agent.get("calculator_results", [])[:12]:
            if not isinstance(result, dict):
                continue
            calculator_views.append(
                {
                    key: _clean_text(result.get(key), max_length=240)
                    for key in (
                        "tool_call_id",
                        "operation",
                        "formula",
                        "substituted_formula",
                        "result",
                        "result_unit",
                        "currency",
                        "scale",
                        "error",
                        "error_code",
                        "instruction",
                    )
                    if result.get(key) is not None
                }
                | {
                    key: [str(item)[:32] for item in result.get(key, [])[:20]]
                    for key in (
                        "input_fact_ids",
                        "source_ids",
                        "requested_fact_ids",
                        "missing_fact_ids",
                    )
                    if isinstance(result.get(key), list)
                }
                | {"calculation_skipped": bool(result.get("calculation_skipped"))}
            )
        agent_view["calculator_results"] = calculator_views
        sanitized["agent"] = agent_view

    retrieval = trace.get("retrieval")
    if isinstance(retrieval, dict):
        sanitized["retrieval"] = {
            "tool": _clean_text(retrieval.get("tool"), max_length=80),
            "source_ids": [
                str(item)[:32] for item in retrieval.get("source_ids", [])[:24]
            ],
            "source_groups": [
                [str(part)[:64] for part in group[:3]]
                for group in retrieval.get("source_groups", [])[:24]
                if isinstance(group, (list, tuple))
            ],
        }
    return sanitized
