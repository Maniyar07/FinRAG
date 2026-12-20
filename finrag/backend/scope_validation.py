from __future__ import annotations

from typing import Any

from fastapi import Request

from backend.errors import REQUEST_ID_RE, ApiProblem, _request_ids
from backend.models import (
    ChatRequest,
    ChatResponse,
    PendingClarificationPayload,
    RequestMetricsView,
    ScopePayload,
    ScopeView,
    SourceView,
)
from backend.service_manager import ServiceManager
from backend.trace_sanitizer import _clean_text, _safe_filename, _sanitize_trace
from src.app.chat_service import ChatService
from src.generation.citations import compact_citations
from src.retrieval.clarification_policy import merge_clarification_reply
from src.schemas import ChatResult, PendingClarification, Scope
from src.telemetry import RequestMetrics


def _manager(request: Request) -> ServiceManager:
    manager = getattr(request.app.state, "service_manager", None)
    if manager is None or not manager.ready:
        raise ApiProblem(503, "service_unavailable", "FinRAG is not ready.")
    return manager


def _service_for_request(manager: ServiceManager, payload: ChatRequest) -> ChatService:
    try:
        return manager.get(payload.index_version)
    except KeyError as exc:
        raise ApiProblem(
            422,
            "invalid_index_version",
            "The selected index is not available from this server.",
        ) from exc


def _available_dimensions(service: ChatService) -> tuple[set[str], set[str], set[str]]:
    keys = {
        (str(ticker), str(year), str(doc_type))
        for ticker, year, doc_type in service.available_keys
    }
    return (
        {ticker for ticker, _, _ in keys},
        {year for _, year, _ in keys},
        {doc_type for _, _, doc_type in keys},
    )


def _validate_scope_values(
    value: ScopePayload,
    *,
    service: ChatService,
    field_name: str,
) -> None:
    tickers, years, document_types = _available_dimensions(service)
    invalid_tickers = sorted(set(value.tickers) - tickers)
    invalid_years = sorted(set(value.years) - years)
    requested_types = set(value.required_doc_types)
    if value.doc_type:
        requested_types.add(value.doc_type)
    invalid_types = sorted(requested_types - document_types)
    invalid_group_tickers = sorted(
        {ticker for ticker, _ in value.requested_groups} - tickers
    )
    invalid_group_years = sorted({year for _, year in value.requested_groups} - years)

    if invalid_tickers or invalid_group_tickers:
        raise ApiProblem(
            422,
            "invalid_scope",
            f"{field_name} contains a company that is not in the selected index.",
        )
    if invalid_years or invalid_group_years:
        raise ApiProblem(
            422,
            "invalid_scope",
            f"{field_name} contains a fiscal year that is not in the selected index.",
        )
    if invalid_types:
        raise ApiProblem(
            422,
            "invalid_scope",
            f"{field_name} contains a document type that is not in the selected index.",
        )


def _scope_from_payload(value: ScopePayload) -> Scope:
    return Scope(
        tickers=tuple(value.tickers),
        years=tuple(value.years),
        doc_type=value.doc_type,
        requested_groups=tuple(value.requested_groups),
        required_doc_types=tuple(value.required_doc_types),
    )


def _pending_from_payload(
    value: PendingClarificationPayload | None,
) -> PendingClarification | None:
    if value is None:
        return None
    return PendingClarification(
        original_question=value.original_question,
        scope=_scope_from_payload(value.scope),
        candidate_tickers=tuple(value.candidate_tickers),
        missing_fields=tuple(value.missing_fields),
        query_expansions=tuple(value.query_expansions),
    )


def _prepare_call(
    service: ChatService, payload: ChatRequest
) -> tuple[Scope, Scope, list[dict[str, str]], PendingClarification | None]:
    previous = payload.previous_scope
    _validate_scope_values(previous, service=service, field_name="previous_scope")
    pending_payload = payload.pending_clarification
    pending = _pending_from_payload(pending_payload)
    # A new substantive question supersedes an old clarification. Detect that
    # before validating the stored scope so stale state from another index
    # cannot block an unrelated request.
    if (
        pending is not None
        and merge_clarification_reply(
            pending, payload.question, available_keys=service.available_keys
        )
        is None
    ):
        pending = None
        pending_payload = None
    if pending_payload is not None:
        _validate_scope_values(
            pending_payload.scope,
            service=service,
            field_name="pending_clarification.scope",
        )
        available_tickers, _, _ = _available_dimensions(service)
        if set(pending_payload.candidate_tickers) - available_tickers:
            raise ApiProblem(
                422,
                "invalid_scope",
                "pending_clarification contains an unavailable candidate company.",
            )

    tickers, years, document_types = _available_dimensions(service)
    filters = payload.filters
    if filters.company and filters.company not in tickers:
        raise ApiProblem(422, "invalid_filter", "The company filter is unavailable.")
    if filters.fiscal_year and filters.fiscal_year not in years:
        raise ApiProblem(
            422, "invalid_filter", "The fiscal-year filter is unavailable."
        )
    if filters.document_type and filters.document_type not in document_types:
        raise ApiProblem(
            422, "invalid_filter", "The document-type filter is unavailable."
        )

    ui_scope = Scope(
        tickers=(filters.company,) if filters.company else (),
        years=(filters.fiscal_year,) if filters.fiscal_year else (),
        doc_type=filters.document_type,
    )
    history = [message.model_dump() for message in payload.history]
    return ui_scope, _scope_from_payload(previous), history, pending


def _scope_view(scope: Scope) -> ScopeView:
    return ScopeView(
        tickers=list(scope.tickers),
        years=list(scope.years),
        doc_type=scope.doc_type,
        requested_groups=list(scope.requested_groups),
        required_doc_types=list(scope.required_doc_types),
        label=scope.label(),
        complete=scope.complete,
    )


def _pending_view(
    pending: PendingClarification | None,
) -> PendingClarificationPayload | None:
    if pending is None:
        return None
    return PendingClarificationPayload(
        original_question=pending.original_question,
        scope=ScopePayload(
            tickers=list(pending.scope.tickers),
            years=list(pending.scope.years),
            doc_type=pending.scope.doc_type,
            requested_groups=list(pending.scope.requested_groups),
            required_doc_types=list(pending.scope.required_doc_types),
        ),
        candidate_tickers=list(pending.candidate_tickers),
        missing_fields=list(pending.missing_fields),
        query_expansions=list(pending.query_expansions),
    )


def _source_view(source: dict[str, Any]) -> SourceView | None:
    source_id = _clean_text(source.get("id"), max_length=32)
    if source_id is None:
        return None
    return SourceView(
        id=source_id,
        ticker=_clean_text(source.get("ticker"), max_length=32),
        fiscal_year=_clean_text(source.get("fiscal_year"), max_length=16),
        fiscal_period=_clean_text(source.get("fiscal_period"), max_length=120),
        fiscal_year_end=_clean_text(source.get("fiscal_year_end"), max_length=120),
        fiscal_q4_months=_clean_text(source.get("fiscal_q4_months"), max_length=120),
        doc_type=_clean_text(source.get("doc_type"), max_length=32),
        source=_safe_filename(source.get("source")),
        section=_clean_text(source.get("section"), max_length=500),
        pdf_page=_clean_text(source.get("pdf_page"), max_length=64),
        period_end_date=_clean_text(source.get("period_end_date"), max_length=64),
        call_date=_clean_text(source.get("call_date"), max_length=64),
        speaker=_clean_text(source.get("speaker"), max_length=200),
        speaker_role=_clean_text(source.get("speaker_role"), max_length=200),
        evidence_text=str(source.get("evidence_text") or ""),
    )


def _chat_response(
    result: ChatResult,
    *,
    metrics: RequestMetrics,
    request: Request,
    include_trace: bool,
    allow_traces: bool,
) -> ChatResponse:
    request_id, fallback_trace_id = _request_ids(request)
    result_trace = result.trace if isinstance(result.trace, dict) else {}
    candidate_trace_id = str(result_trace.get("trace_id", ""))
    trace_id = (
        candidate_trace_id
        if REQUEST_ID_RE.fullmatch(candidate_trace_id)
        else fallback_trace_id
    )
    sources = [
        view
        for source in result.sources
        if isinstance(source, dict)
        for view in [_source_view(source)]
        if view is not None
    ]
    decision = getattr(result.decision, "value", str(result.decision))
    answer, source_data = compact_citations(
        str(result.answer), [source.model_dump() for source in sources]
    )
    return ChatResponse(
        request_id=request_id,
        trace_id=trace_id,
        decision=str(decision),
        answer=answer,
        scope=_scope_view(result.scope),
        inherited_fields=[str(item) for item in result.inherited_fields],
        sources=[SourceView.model_validate(source) for source in source_data],
        metrics=RequestMetricsView(
            latency_ms=metrics.latency_ms,
            llm_calls=metrics.llm_calls,
            input_tokens=metrics.input_tokens,
            cached_input_tokens=metrics.cached_input_tokens,
            output_tokens=metrics.output_tokens,
            total_tokens=metrics.total_tokens,
            estimated_cost_usd=metrics.estimated_cost_usd,
            models=[str(model)[:120] for model in metrics.models[:8]],
            stages=metrics.stages,
            embedding_calls=metrics.embedding_calls,
            embedding_input_tokens=metrics.embedding_input_tokens,
            embedding_cost_usd=metrics.embedding_cost_usd,
            total_token_cost_usd=metrics.total_token_cost_usd,
            known_token_cost_usd=metrics.known_token_cost_usd,
            cost_complete=metrics.cost_complete,
            cost_issues=list(metrics.cost_issues),
            pricing_revision=metrics.pricing_revision,
        ),
        pending_clarification=_pending_view(result.pending_clarification),
        trace=_sanitize_trace(result_trace) if include_trace and allow_traces else None,
    )
