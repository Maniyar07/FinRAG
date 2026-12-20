from __future__ import annotations

import json
import re
from typing import Any

from src.schemas import Scope


def scope_data(scope: Scope) -> dict[str, Any]:
    return {
        "tickers": list(scope.tickers),
        "years": list(scope.years),
        "doc_type": scope.doc_type,
        "required_doc_types": list(scope.required_doc_types),
        "requested_groups": [list(group) for group in scope.groups],
    }


def message_value(message: Any, key: str, default: Any = None) -> Any:
    if isinstance(message, dict):
        return message.get(key, default)
    return getattr(message, key, default)


def message_kind(message: Any) -> str | None:
    kind = message_value(message, "type")
    if kind is None:
        kind = message_value(message, "role")
    return str(kind).casefold() if kind is not None else None


def message_text(message: Any) -> str:
    content = message_value(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                chunks.append(item["text"])
            else:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    chunks.append(text)
        return "\n".join(chunk for chunk in chunks if chunk).strip()
    return str(content or "").strip()


def latest_question_from_messages(messages: object) -> str:
    if not isinstance(messages, (list, tuple)):
        return ""
    for message in reversed(messages):
        role = message_value(message, "role") or message_value(message, "type")
        if str(role).casefold() not in {"user", "human"}:
            continue
        content = message_text(message)
        marker = "User question:"
        return content.rsplit(marker, 1)[-1].strip() if marker in content else content
    return ""


def extract_agent_sources(messages: list[Any]) -> list[dict]:
    """Collect the evidence payloads returned by graph search tools."""
    sources: list[dict] = []
    seen: dict[tuple[str, str, str, str, str], dict] = {}
    for message in messages:
        if message_kind(message) != "tool":
            continue
        try:
            payload = json.loads(message_text(message))
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or not isinstance(
            payload.get("sources"), list
        ):
            continue
        evidence_by_id: dict[str, str] = {}
        context = payload.get("context")
        if isinstance(context, str):
            blocks = re.split(
                r"(?=^\[SOURCE\s+S\d+\s*\|)", context, flags=re.MULTILINE
            )
            for block in blocks:
                header = re.match(r"^\[SOURCE\s+(S\d+)\s*\|[^\]]*\]\s*\n?", block)
                if header:
                    evidence_by_id[header.group(1)] = block[header.end() :].strip()
        for source in payload["sources"]:
            if not isinstance(source, dict):
                continue
            item = dict(source)
            item.setdefault("ticker", payload.get("ticker"))
            item.setdefault(
                "fiscal_year", payload.get("filing_year", payload.get("year"))
            )
            item.setdefault("doc_type", payload.get("doc_type"))
            item.setdefault(
                "evidence_text",
                evidence_by_id.get(str(item.get("id") or ""), ""),
            )
            identity = (
                str(item.get("ticker") or ""),
                str(item.get("fiscal_year") or ""),
                str(item.get("doc_type") or ""),
                str(item.get("id") or ""),
                str(item.get("parent_id") or item.get("id") or ""),
            )
            if identity in seen:
                previous = seen[identity]
                old = str(previous.get("evidence_text") or "")
                new = str(item.get("evidence_text") or "")
                if old in new:
                    previous["evidence_text"] = new
                elif new and new not in old:
                    previous["evidence_text"] = old + "\n\n" + new
                continue
            seen[identity] = item
            sources.append(item)
    return sources


def extract_agent_tool_diagnostics(messages: list[Any]) -> dict[str, Any]:
    """Capture compact tool inputs and outputs without duplicating filing text."""
    calls: list[str] = []
    call_details: list[dict[str, Any]] = []
    results: list[dict] = []
    calculator_results: list[dict] = []
    for message in messages:
        kind = message_kind(message)
        if kind in {"ai", "assistant"}:
            for call in message_value(message, "tool_calls", ()) or ():
                if isinstance(call, dict):
                    name = call.get("name")
                    function = call.get("function")
                    if name is None and isinstance(function, dict):
                        name = function.get("name")
                    arguments = call.get("args")
                    if arguments is None and isinstance(function, dict):
                        arguments = function.get("arguments")
                    call_id = call.get("id") or call.get("tool_call_id")
                else:
                    name = getattr(call, "name", None)
                    arguments = getattr(call, "args", None)
                    call_id = getattr(call, "id", None)
                if name:
                    tool_name = str(name)
                    calls.append(tool_name)
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except json.JSONDecodeError:
                            arguments = {"raw": arguments[:1000]}
                    call_details.append(
                        {
                            "id": str(call_id) if call_id is not None else None,
                            "name": tool_name,
                            "arguments": (
                                arguments if isinstance(arguments, (dict, list)) else {}
                            ),
                        }
                    )
            continue
        if kind != "tool":
            continue

        content = message_text(message)
        try:
            payload = json.loads(content)
        except (TypeError, json.JSONDecodeError):
            payload = None
        entry: dict[str, Any] = {
            "name": message_value(message, "name"),
            "status": message_value(message, "status", "success"),
            "tool_call_id": message_value(message, "tool_call_id"),
        }
        if isinstance(payload, dict):
            raw_sources = payload.get("sources", ())
            raw_facts = payload.get("validated_facts", ())
            raw_sources = raw_sources if isinstance(raw_sources, list) else []
            raw_facts = raw_facts if isinstance(raw_facts, list) else []
            entry["source_count"] = len(raw_sources)
            context = payload.get("context")
            if isinstance(context, str):
                entry["context_chars"] = len(context)
            entry["source_ids"] = [
                str(source.get("id"))
                for source in raw_sources
                if isinstance(source, dict) and source.get("id") is not None
            ]
            if not entry["source_ids"] and isinstance(payload.get("source_ids"), list):
                entry["source_ids"] = [
                    str(source_id) for source_id in payload["source_ids"]
                ]
            entry["validated_fact_count"] = len(raw_facts)
            if payload.get("plan_validated") is not None:
                entry["plan_validated"] = payload["plan_validated"]
                if isinstance(payload.get("plan"), dict):
                    entry["request_plan"] = payload["plan"]
            if payload.get("context_tokens") is not None:
                entry["context_tokens"] = payload["context_tokens"]
            for field in (
                "coverage",
                "recovery_attempted",
                "recovery_exhausted",
                "statement_completeness",
                "statement_id",
                "answer_validated",
                "complete",
                "missing_requirement_ids",
                "final_answer_attempts",
                "request_coverage",
            ):
                if field in payload:
                    entry[field] = payload[field]
            if payload.get("validation_error"):
                entry["error"] = payload["validation_error"]
                entry["status"] = "error"
                entry["error_code"] = "answer_validation_rejected"
            if payload.get("candidate_count") is not None:
                entry["candidate_count"] = payload["candidate_count"]
            if isinstance(payload.get("covered_groups"), list):
                entry["covered_groups"] = payload["covered_groups"]
            if isinstance(payload.get("retrieval_diagnostics"), dict):
                entry["retrieval_diagnostics"] = payload["retrieval_diagnostics"]
            fact_fields = (
                "fact_id",
                "ticker",
                "metric",
                "period",
                "raw_value",
                "numeric_value",
                "base_value",
                "value_type",
                "normalized_unit",
                "currency",
                "scale",
                "accounting_basis",
                "source_id",
                "row_label",
                "column_label",
                "validation_checks",
                "requirement_id",
                "evidence_excerpt",
                "value_qualifier",
                "evidence_context",
            )
            entry["validated_facts"] = [
                {key: fact.get(key) for key in fact_fields if key in fact}
                for fact in raw_facts
                if isinstance(fact, dict)
            ]
            entry["sources"] = [
                {
                    key: source.get(key)
                    for key in (
                        "id",
                        "ticker",
                        "fiscal_year",
                        "doc_type",
                        "source",
                        "section",
                        "pdf_page",
                        "parent_id",
                        "evidence_mode",
                    )
                    if key in source
                }
                for source in raw_sources
                if isinstance(source, dict)
            ]
            for field in (
                "ticker",
                "filing_year",
                "year",
                "doc_type",
                "statement_type",
            ):
                if payload.get(field) is not None:
                    entry[field] = payload[field]
            if payload.get("rejected_fact_count") is not None:
                entry["rejected_fact_count"] = payload["rejected_fact_count"]
            if isinstance(payload.get("scope_adjustment"), dict):
                entry["scope_adjustment"] = payload["scope_adjustment"]
            raw_rejections = payload.get("rejected_facts", ())
            if isinstance(raw_rejections, list):
                entry["rejected_facts"] = [
                    {
                        key: rejected.get(key)
                        for key in (
                            "source_id",
                            "metric",
                            "reason",
                            "period",
                            "raw_value",
                            "row_label",
                            "column_label",
                        )
                        if key in rejected
                    }
                    for rejected in raw_rejections
                    if isinstance(rejected, dict)
                ]

            calc_fields = (
                "operation",
                "formula",
                "substituted_formula",
                "result",
                "result_unit",
                "currency",
                "scale",
                "input_fact_ids",
                "source_ids",
                "requested_fact_ids",
                "missing_fact_ids",
                "available_validated_facts",
                "error",
                "instruction",
                "calculation_skipped",
                "error_code",
                "error_type",
                "retryable",
                "error_detail",
                "calculation_id",
                "periods",
                "planned_input_requirement_ids",
                "input_order_adjusted",
            )
            if "calculator" in str(entry["name"] or "").casefold() or (
                "operation" in payload and "result" in payload
            ):
                calculator_result = {
                    key: payload.get(key) for key in calc_fields if key in payload
                }
                entry["calculator_result"] = calculator_result
                calculator_results.append(
                    {"tool_call_id": entry["tool_call_id"], **calculator_result}
                )
            if isinstance(payload.get("automatic_calculator_results"), list):
                entry["automatic_calculator_results"] = payload[
                    "automatic_calculator_results"
                ]
                calculator_results.extend(
                    {
                        "tool_call_id": entry["tool_call_id"],
                        "execution_mode": "planned",
                        **{
                            key: calculation[key]
                            for key in calc_fields
                            if key in calculation
                        },
                    }
                    for calculation in payload["automatic_calculator_results"]
                    if isinstance(calculation, dict)
                )
            if payload.get("error"):
                entry["error"] = str(payload["error"])[:300]
                entry["status"] = "error"
                for field in (
                    "error_code",
                    "error_type",
                    "retryable",
                    "error_detail",
                ):
                    if field in payload:
                        entry[field] = payload[field]
            elif (
                str(entry.get("status") or "").casefold() == "error"
                and not entry.get("error")
            ):
                entry["error"] = content[:300]
        elif entry["status"] == "error":
            # Framework validation messages put the actual field error after
            # echoed arguments; preserve that detail for evaluation/debugging.
            entry["error"] = content[-600:]
        results.append(entry)
    return {
        "tool_calls": calls,
        "tool_call_details": call_details,
        "tool_results": results,
        "calculator_results": calculator_results,
    }
