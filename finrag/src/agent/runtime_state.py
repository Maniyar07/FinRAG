"""State inspection and JSON payload helpers for FinRAG agent tools."""

from __future__ import annotations

import hashlib
import json
import re

from langchain.tools import ToolRuntime

from src.agent.tool_schemas import (
    RequestPlanInput,
    _normalized_doc_type,
    _scope_doc_types,
)
from src.financial.models import RejectedFinancialFact, ValidatedFinancialFact
from src.retrieval.token_budget import count_tokens
from src.schemas import RetrievalBundle, Scope

_SOURCE_FIELDS = (
    "id",
    "parent_id",
    "evidence_id",
    "ticker",
    "fiscal_year",
    "doc_type",
    "source",
    "section",
    "pdf_page",
    "score",
    "parent_complete",
    "evidence_mode",
    "evidence_queries",
)


def _json_text(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _ensure_scope_is_permitted(requested: Scope, permitted: Scope | None) -> None:
    if permitted is None:
        return
    if not permitted.complete:
        raise ValueError("The permitted company and year scope must be complete")
    if not set(requested.groups).issubset(set(permitted.groups)):
        raise ValueError("Tool request exceeds the permitted company/year scope")
    if not _scope_doc_types(requested).issubset(_scope_doc_types(permitted)):
        raise ValueError("Tool request exceeds the permitted document-type scope")


def _locked_scope_from_runtime(runtime: ToolRuntime) -> Scope | None:
    """Read the server-resolved scope attached to the latest user message."""
    messages = runtime.state.get("messages", ())
    if not isinstance(messages, (list, tuple)):
        return None
    prefix = "Application-resolved scope (locked):"
    for message in reversed(messages):
        if isinstance(message, dict):
            role = str(message.get("type") or message.get("role") or "").casefold()
            content = message.get("content", "")
        else:
            role = str(getattr(message, "type", "")).casefold()
            content = getattr(message, "content", "")
        if role not in {"human", "user"}:
            continue
        if isinstance(content, list):
            content = " ".join(
                str(item.get("text", "")) if isinstance(item, dict) else str(item)
                for item in content
            )
        if not isinstance(content, str) or prefix not in content:
            continue
        encoded_scope = content.split(prefix, 1)[1].splitlines()[0].strip()
        try:
            payload = json.loads(encoded_scope)
            groups = tuple(
                (str(group[0]), str(group[1]))
                for group in payload["requested_groups"]
                if isinstance(group, (list, tuple)) and len(group) == 2
            )
            document_types = tuple(
                str(value).upper().replace("-", "")
                for value in payload.get("required_doc_types", ())
            )
            doc_type = payload.get("doc_type")
            if not groups:
                raise ValueError("The locked scope has no company/year groups")
            return Scope(
                requested_groups=groups,
                doc_type=(
                    str(doc_type).upper().replace("-", "") if doc_type else None
                ),
                required_doc_types=document_types,
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(
                "The application-resolved search scope is invalid"
            ) from error
    return None


def _latest_user_question(runtime: ToolRuntime) -> str:
    """Return the latest user question, excluding the application's scope header."""
    messages = runtime.state.get("messages", ())
    if not isinstance(messages, (list, tuple)):
        return ""
    for message in reversed(messages):
        if isinstance(message, dict):
            role = str(message.get("type") or message.get("role") or "").casefold()
            content = message.get("content", "")
        else:
            role = str(getattr(message, "type", "")).casefold()
            content = getattr(message, "content", "")
        if role not in {"human", "user"}:
            continue
        if isinstance(content, list):
            content = " ".join(
                str(item.get("text", "")) if isinstance(item, dict) else str(item)
                for item in content
            )
        if not isinstance(content, str):
            continue
        marker = "User question:"
        if marker in content:
            return content.rsplit(marker, 1)[1].strip()
        return content.strip()
    return ""


def _request_plan_from_runtime(runtime: ToolRuntime) -> RequestPlanInput | None:
    """Load the validated plan emitted earlier in this graph invocation."""
    messages = runtime.state.get("messages", ())
    if not isinstance(messages, (list, tuple)):
        return None
    calls: dict[str, str] = {}
    results: dict[str, str] = {}
    for message in messages:
        if isinstance(message, dict):
            kind = str(message.get("type", message.get("role", ""))).casefold()
            tool_calls = message.get("tool_calls", ()) or ()
            name = message.get("name")
            call_id = message.get("tool_call_id")
            content = message.get("content", "")
        else:
            kind = str(getattr(message, "type", getattr(message, "role", ""))).casefold()
            tool_calls = getattr(message, "tool_calls", ()) or ()
            name = getattr(message, "name", None)
            call_id = getattr(message, "tool_call_id", None)
            content = getattr(message, "content", "")
        if kind in {"ai", "assistant"}:
            for call in tool_calls:
                if isinstance(call, dict):
                    call_name = call.get("name")
                    raw_id = call.get("id")
                else:
                    call_name = getattr(call, "name", None)
                    raw_id = getattr(call, "id", None)
                if call_name == "plan_financial_request" and raw_id:
                    calls[str(raw_id)] = str(call_name)
        elif kind == "tool" and name == "plan_financial_request":
            if call_id and isinstance(content, str):
                results[str(call_id)] = content
    for call_id in reversed(tuple(calls)):
        content = results.get(call_id)
        if content:
            try:
                payload = json.loads(content)
                if payload.get("plan_validated"):
                    return RequestPlanInput.model_validate(payload["plan"])
            except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
                continue
    return None


def _prior_search_state(runtime: ToolRuntime) -> tuple[dict, dict, int]:
    """Read this graph run's plans, retrieved parents, token use, and tool calls."""
    messages = runtime.state.get("messages", ())
    payloads: dict[tuple[str, str, str, str], dict] = {}
    parents: dict[tuple[str, str, str], set[str]] = {}
    complete_parents: dict[tuple[str, str, str], set[str]] = {}
    refined_requirements: set[str] = set()
    searched_groups: set[tuple[str, str, str]] = set()
    chars: dict[tuple[str, str, str], int] = {}
    tokens: dict[tuple[str, str, str], int] = {}
    completed_actions = 0
    if not isinstance(messages, (list, tuple)):
        return (
            payloads,
            {
                "parents": parents,
                "complete_parents": complete_parents,
                "refined_requirements": refined_requirements,
                "searched_groups": searched_groups,
                "chars": chars,
                "tokens": tokens,
            },
            completed_actions,
        )

    calls: dict[str, tuple[str, dict]] = {}
    results: dict[str, tuple[str, str]] = {}
    for message in messages:
        if isinstance(message, dict):
            kind = message.get("type", message.get("role"))
            tool_calls = message.get("tool_calls", ())
            name = message.get("name")
            call_id = message.get("tool_call_id")
            content = message.get("content", "")
        else:
            kind = getattr(message, "type", None)
            tool_calls = getattr(message, "tool_calls", ())
            name = getattr(message, "name", None)
            call_id = getattr(message, "tool_call_id", None)
            content = getattr(message, "content", "")
        if str(kind).casefold() in {"ai", "assistant"}:
            for call in tool_calls or ():
                if isinstance(call, dict):
                    call_name, args, raw_id = (
                        call.get("name"),
                        call.get("args", {}),
                        call.get("id"),
                    )
                else:
                    call_name = getattr(call, "name", None)
                    args = getattr(call, "args", {})
                    raw_id = getattr(call, "id", None)
                if call_name and raw_id:
                    calls[str(raw_id)] = (
                        str(call_name),
                        args if isinstance(args, dict) else {},
                    )
        elif str(kind).casefold() == "tool":
            if isinstance(content, str) and call_id:
                results[str(call_id)] = (str(name or ""), content)

    for call_id, (name, arguments) in calls.items():
        result = results.get(call_id)
        if result and result[0] in {
            "search_financial_documents",
            "get_financial_statement",
            "financial_calculator",
            "plan_financial_request",
        }:
            completed_actions += 1
        if not result or result[0] not in {
            "search_financial_documents",
            "get_financial_statement",
        }:
            continue
        try:
            payload = json.loads(result[1])
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        ticker = str(payload.get("ticker", arguments.get("ticker", ""))).upper()
        year = str(payload.get("filing_year", arguments.get("filing_year", "")))
        doc_type = (
            _normalized_doc_type(payload.get("doc_type", arguments.get("doc_type", "")))
            or ""
        )
        group = (ticker, year, doc_type)
        context = payload.get("context")
        if not isinstance(context, str):
            continue
        if group in searched_groups:
            refined_requirements.update(
                arguments.get("unresolved_requirement_ids") or ()
            )
        searched_groups.add(group)
        chars[group] = chars.get(group, 0) + len(context)
        tokens[group] = tokens.get(group, 0) + int(
            payload.get("context_tokens") or count_tokens(context)
        )
        for source in payload.get("sources", ()):
            if isinstance(source, dict):
                parent_id = str(source.get("parent_id") or source.get("id") or "")
                if parent_id:
                    parents.setdefault(group, set()).add(parent_id)
                    if source.get("parent_complete") is True:
                        complete_parents.setdefault(group, set()).add(parent_id)
        if name in {"search_financial_documents", "get_financial_statement"}:
            key = (
                str(arguments.get("ticker", "")).upper(),
                str(arguments.get("filing_year", "")),
                _normalized_doc_type(arguments.get("doc_type", "")) or "",
                str(arguments.get("query") or arguments.get("statement_type", ""))
                .strip()
                .casefold(),
            )
            payloads[key] = payload
    return (
        payloads,
        {
            "parents": parents,
            "complete_parents": complete_parents,
            "refined_requirements": refined_requirements,
            "searched_groups": searched_groups,
            "chars": chars,
            "tokens": tokens,
        },
        completed_actions,
    )


def _parallel_group_call_count(
    runtime: ToolRuntime,
    *,
    ticker: str,
    filing_year: str,
    doc_type: str,
    request_scope: Scope,
) -> int:
    """Elect the first same-group search to retrieve all planned requirements."""
    call_id = getattr(runtime, "tool_call_id", None)
    messages = runtime.state.get("messages", ())
    if not call_id or not isinstance(messages, (list, tuple)):
        return 1
    for message in reversed(messages):
        calls = (
            message.get("tool_calls", ())
            if isinstance(message, dict)
            else getattr(message, "tool_calls", ())
        )
        if not any(
            str(call.get("id")) == str(call_id)
            if isinstance(call, dict)
            else str(getattr(call, "id", "")) == str(call_id)
            for call in calls or ()
        ):
            continue
        matching_call_ids = []
        for call in calls or ():
            if isinstance(call, dict):
                name, args = call.get("name"), call.get("args", {})
            else:
                name, args = getattr(call, "name", None), getattr(call, "args", {})
            if (
                name == "search_financial_documents"
                and isinstance(args, dict)
                and str(args.get("ticker", "")).upper() == ticker
                and _normalized_doc_type(
                    args.get(
                        "doc_type",
                        "10K" if name == "get_financial_statement" else None,
                    )
                )
                == doc_type
            ):
                requested_year = str(args.get("filing_year", ""))
                allowed_years = {
                    year
                    for group_ticker, year, group_type in request_scope.retrieval_groups
                    if group_ticker == ticker
                    and (
                        group_type is None
                        or _normalized_doc_type(group_type) == doc_type
                    )
                }
                effective_year = (
                    requested_year
                    if requested_year in allowed_years or len(allowed_years) != 1
                    else next(iter(allowed_years))
                )
                if effective_year == filing_year:
                    matching_call_ids.append(
                        str(
                            call.get("id")
                            if isinstance(call, dict)
                            else getattr(call, "id", "")
                        )
                    )
        if str(call_id) not in matching_call_ids:
            return 1
        return len(matching_call_ids) if str(call_id) == matching_call_ids[0] else 0
    return 1


def _fact_summaries(
    facts: dict[str, ValidatedFinancialFact],
) -> list[dict[str, str]]:
    """Return compact, validated fact references that let the agent recover."""
    summaries = [
        {
            "fact_id": fact.fact_id,
            "ticker": fact.ticker,
            "metric": fact.metric,
            "period": fact.period,
            "raw_value": fact.raw_value,
            "source_id": fact.source_id,
            "value_type": fact.value_type.value,
            "normalized_unit": fact.normalized_unit,
            "currency": fact.currency,
            "scale": fact.scale,
            "row_label": fact.row_label,
            "column_label": fact.column_label,
        }
        for fact in facts.values()
    ]
    summaries.sort(
        key=lambda item: (
            item["ticker"],
            item["period"],
            item["metric"].casefold(),
            item["fact_id"],
        )
    )
    return summaries[:40]


def _source_metadata(source: dict) -> dict[str, object]:
    return {
        key: source[key]
        for key in _SOURCE_FIELDS
        if key in source and source[key] is not None
    }


def _bundle_payload(
    bundle: RetrievalBundle,
    *,
    ticker: str,
    filing_year: str,
    doc_type: str,
    facts: tuple[ValidatedFinancialFact, ...],
    rejected_facts: tuple[RejectedFinancialFact, ...],
) -> dict[str, object]:
    group = f"{ticker}|{filing_year}|{doc_type.upper().replace('-', '')}"
    source_id_map = {}
    for source in bundle.sources:
        source_id = str(source.get("id") or "")
        if not source_id:
            continue
        stable_source = (
            source.get("evidence_id")
            or source.get("parent_id")
            or source.get("source_hash")
            or source_id
        )
        identity = f"{group}|{stable_source}"
        digest = hashlib.blake2b(identity.encode("utf-8"), digest_size=8).digest()
        source_id_map[source_id] = f"S{int.from_bytes(digest, 'big')}"
    sources = []
    for source in bundle.sources:
        metadata = _source_metadata(source)
        source_id = str(source.get("id") or "")
        if source_id in source_id_map:
            metadata["id"] = source_id_map[source_id]
        sources.append(metadata)
    context = re.sub(
        r"\[SOURCE\s+(S\d+)(?=\s*\|)",
        lambda match: f"[SOURCE {source_id_map.get(match.group(1), match.group(1))}",
        bundle.context,
    )
    remapped_facts = [
        fact.model_copy(
            update={"source_id": source_id_map.get(fact.source_id, fact.source_id)}
        ).model_dump(mode="json")
        for fact in facts
    ]
    remapped_rejections = [
        rejected.model_copy(
            update={
                "source_id": source_id_map.get(rejected.source_id, rejected.source_id)
            }
        ).model_dump(mode="json")
        for rejected in rejected_facts
    ]
    return {
        "ticker": ticker,
        "filing_year": filing_year,
        "doc_type": doc_type,
        "context": context,
        "context_tokens": count_tokens(context),
        "sources": sources,
        "candidate_count": bundle.candidate_count,
        "covered_groups": [list(group) for group in bundle.covered_groups],
        "retrieval_diagnostics": bundle.diagnostics,
        "validated_facts": remapped_facts,
        "rejected_fact_count": len(remapped_rejections),
        "rejected_facts": remapped_rejections,
    }


def _facts_from_tool_messages(
    messages: object,
) -> tuple[dict[str, ValidatedFinancialFact], dict[str, dict]]:
    """Load validated facts with the source scope that backs each fact."""
    facts: dict[str, ValidatedFinancialFact] = {}
    source_metadata: dict[str, dict] = {}
    if not isinstance(messages, (list, tuple)):
        return facts, source_metadata

    allowed_tool_names = {
        "search_financial_documents",
        "get_financial_statement",
    }
    for message in messages:
        name = (
            message.get("name")
            if isinstance(message, dict)
            else getattr(message, "name", None)
        )
        content = (
            message.get("content")
            if isinstance(message, dict)
            else getattr(message, "content", None)
        )
        if name not in allowed_tool_names:
            continue
        if not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        evidence_blocks = {}
        for block in re.split(
            r"(?=^\[SOURCE\s+S\d+\s*\|)", str(payload.get("context") or ""), flags=re.M
        ):
            header = re.match(r"^\[SOURCE\s+(S\d+)\s*\|[^\]]*\]\s*\n?", block)
            if header:
                evidence_blocks[header.group(1)] = block[header.end() :].strip()
        for source in payload.get("sources", ()):
            if isinstance(source, dict) and source.get("id"):
                source_id = str(source["id"]).upper()
                evidence = str(
                    source.get("evidence_text") or evidence_blocks.get(source_id, "")
                )
                previous = source_metadata.get(source_id, {}).get("evidence_text", "")
                if evidence in previous:
                    evidence = previous
                elif previous and previous not in evidence:
                    evidence = previous + "\n\n" + evidence
                source_metadata[source_id] = {
                    **source,
                    "id": source_id,
                    "evidence_text": evidence,
                    "ticker": source.get("ticker", payload.get("ticker")),
                    "fiscal_year": source.get(
                        "fiscal_year", payload.get("filing_year")
                    ),
                    "doc_type": source.get("doc_type", payload.get("doc_type")),
                }
        raw_facts = payload.get("validated_facts", ())
        if not isinstance(raw_facts, list):
            continue
        for raw_fact in raw_facts:
            fact = ValidatedFinancialFact.model_validate(raw_fact)
            existing = facts.get(fact.fact_id)
            if existing is not None and (
                existing.ticker.casefold() != fact.ticker.casefold()
                or existing.metric.casefold() != fact.metric.casefold()
                or existing.period.casefold() != fact.period.casefold()
                or existing.raw_value != fact.raw_value
                or existing.numeric_value != fact.numeric_value
                or existing.base_value != fact.base_value
                or existing.value_type != fact.value_type
                or existing.normalized_unit != fact.normalized_unit
                or existing.currency != fact.currency
                or existing.scale != fact.scale
                or (existing.accounting_basis or "").casefold()
                != (fact.accounting_basis or "").casefold()
                or existing.source_id != fact.source_id
                or (existing.row_label or "").casefold()
                != (fact.row_label or "").casefold()
                or (existing.column_label or "").casefold()
                != (fact.column_label or "").casefold()
            ):
                raise ValueError("Conflicting validated facts share a fact ID")
            facts[fact.fact_id] = fact
    return facts, source_metadata
