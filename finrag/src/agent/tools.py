"""Request-scoped LangChain tools for financial filing research."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable

from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, tool

from src.agent.runtime_state import (
    _bundle_payload,
    _ensure_scope_is_permitted,
    _fact_summaries,
    _facts_from_tool_messages,
    _json_text,
    _latest_user_question,
    _locked_scope_from_runtime,
    _parallel_group_call_count,
    _prior_search_state,
    _request_plan_from_runtime,
)
from src.agent.tool_schemas import (
    TICKER_RE,
    YEAR_RE,
    CalculationOperationName,
    CalculatorInput,
    DocumentType,
    EvidenceFinalizationInput,
    FinalAnswerInput,
    PlannedCalculation,
    PlannedRequirement,
    PlanRequestInput,
    RequestedObject,
    RequestPlanInput,
    SearchFilingsInput,
    StatementLookupInput,
    StatementType,
    StrictToolInput,
    _normalized_doc_type,
    _scope_doc_types,
)
from src.config import (
    AGENT_MAX_ACTIONS,
    MAX_CONTEXT_CHARS,
    MAX_CONTEXT_PARENTS,
    MAX_CONTEXT_TOKENS,
)
from src.financial.calculator import CalculationRequest, FinancialCalculator
from src.financial.coverage import fact_coverage
from src.financial.fact_pipeline import FinancialFactPipeline
from src.financial.metric_terms import normalize_financial_term
from src.financial.models import FactValidationResult, ValidatedFinancialFact
from src.generation.evidence_answer import (
    RequirementAnswer,
    render_evidence_answer,
    resolve_evidence_answers,
)
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.structured_lookup import StructuredDocumentLookup
from src.retrieval.token_budget import count_tokens
from src.runtime_errors import tool_error_response
from src.schemas import RetrievalBundle, Scope

__all__ = [
    "CalculationOperationName",
    "CalculatorInput",
    "DocumentType",
    "EvidenceFinalizationInput",
    "FinalAnswerInput",
    "PlanRequestInput",
    "PlannedCalculation",
    "PlannedRequirement",
    "RequestPlanInput",
    "RequestedObject",
    "SearchFilingsInput",
    "StatementLookupInput",
    "StatementType",
    "StrictToolInput",
    "TICKER_RE",
    "YEAR_RE",
    "_facts_from_tool_messages",
    "_normalized_doc_type",
    "_scope_doc_types",
    "create_financial_tools",
]


def create_financial_tools(
    retriever: HybridRetriever,
    calculator: FinancialCalculator,
    *,
    permitted_scope: Scope | None = None,
    fact_pipeline: FinancialFactPipeline | None = None,
    plan_builder: Callable | None = None,
) -> list[BaseTool]:
    """Create request tools over the existing retriever and calculator.

    Set ``permitted_scope`` to enforce the server-resolved user scope. Validated
    facts are recovered from this conversation's LangGraph tool messages, so a
    compiled graph does not share mutable fact state between threads.
    """
    pipeline = fact_pipeline or FinancialFactPipeline()
    parent_store = getattr(
        getattr(retriever, "context_builder", None), "parent_store", None
    )
    structured_lookup = (
        StructuredDocumentLookup(parent_store.root)
        if parent_store is not None
        else None
    )

    @tool(
        "plan_financial_request",
        args_schema=PlanRequestInput if plan_builder else RequestPlanInput,
    )
    def plan_financial_request(
        requirements: list[PlannedRequirement] | None = None,
        calculations: list[PlannedCalculation] | None = None,
        clarification: str | None = None,
        *,
        runtime: ToolRuntime,
    ) -> str:
        """Build the request plan from the original question and locked scope. Call without arguments."""
        existing = _request_plan_from_runtime(runtime)
        if existing is not None:
            return _json_text(
                {"plan_validated": True, "plan": existing.model_dump(mode="json")}
            )
        try:
            locked = _locked_scope_from_runtime(runtime) or permitted_scope
            if locked is None and not clarification:
                raise ValueError(
                    "The application did not provide a locked source scope."
                )
            if plan_builder is not None and not clarification:
                plan = RequestPlanInput.model_validate(
                    plan_builder(
                        _latest_user_question(runtime),
                        locked,
                    )
                )
                clarification = plan.clarification
            else:
                plan = RequestPlanInput(
                    requirements=requirements or [],
                    calculations=calculations or [],
                    clarification=clarification,
                )
            if not clarification:
                if locked is None:
                    raise ValueError(
                        "The application did not provide a locked source scope."
                    )
                plan.validate_scope(locked)
            return _json_text(
                {
                    "plan_validated": True,
                    "plan": plan.model_dump(mode="json"),
                    "source_groups": [
                        {
                            "ticker": ticker,
                            "filing_year": year,
                            "doc_type": doc_type,
                            "requirement_ids": [
                                item.requirement_id
                                for item in plan.requirements
                                if (item.ticker, item.source_year, item.doc_type)
                                == (ticker, year, doc_type)
                            ],
                        }
                        for ticker, year, doc_type in dict.fromkeys(
                            (item.ticker, item.source_year, item.doc_type)
                            for item in plan.requirements
                        )
                    ],
                    "next_step": (
                        "Ask the user this clarification before retrieval."
                        if clarification
                        else "Retrieve once per planned source group and satisfy each requirement."
                    ),
                }
            )
        except ValueError as error:
            return _json_text(
                {
                    "plan_validated": False,
                    "error": " ".join(str(error).split())[:300],
                    "error_code": "invalid_request_plan",
                    "retryable": False,
                    "plan_attempt_exhausted": plan_builder is not None,
                    "instruction": "Planning failed validation; do not retrieve or calculate from an invalid plan.",
                }
            )
        except Exception as error:
            failure = tool_error_response("Request planning", error)
            attempts = sum(
                (
                    message.get("name")
                    if isinstance(message, dict)
                    else getattr(message, "name", None)
                )
                == "plan_financial_request"
                for message in runtime.state.get("messages", ())
            )
            return _json_text(
                {
                    "plan_validated": False,
                    **failure,
                    "plan_attempt_exhausted": not failure["retryable"]
                    or attempts >= 1,
                }
            )

    def search(
        *,
        ticker: str,
        filing_year: str,
        doc_type: str,
        query: str,
        fact_question: str,
        unresolved_requirement_ids: tuple[str, ...] = (),
        preserve_all: bool = False,
        statement_subject: str | None = None,
        runtime: ToolRuntime | None = None,
    ) -> str:
        requested_filing_year = filing_year
        requested_query = query
        statement_type_label = statement_subject
        request_scope = None
        request_plan = (
            _request_plan_from_runtime(runtime) if runtime is not None else None
        )
        if runtime is not None:
            request_scope = _locked_scope_from_runtime(runtime)
            if request_scope is not None and request_plan is None:
                return _json_text(
                    {
                        "request_plan_required": True,
                        "message": "Validate the request plan before retrieving evidence.",
                    }
                )
            if request_plan is not None and request_plan.clarification:
                return _json_text(
                    {
                        "clarification_required": True,
                        "message": request_plan.clarification,
                    }
                )
            if request_scope is not None:
                allowed_years = {
                    group_year
                    for group_ticker, group_year, group_doc_type in request_scope.retrieval_groups
                    if group_ticker == ticker
                    and (
                        group_doc_type is None
                        or _normalized_doc_type(group_doc_type)
                        == _normalized_doc_type(doc_type)
                    )
                }
                if filing_year not in allowed_years and len(allowed_years) == 1:
                    filing_year = next(iter(allowed_years))
        scope = Scope(
            tickers=(ticker,),
            years=(filing_year,),
            doc_type=doc_type,
            requested_groups=((ticker, filing_year),),
        )
        _ensure_scope_is_permitted(scope, permitted_scope)
        if request_scope is not None:
            _ensure_scope_is_permitted(scope, request_scope)

        retrieval_limits: dict[str, int] = {}
        if request_scope is not None:
            group_requirements = [
                item
                for item in request_plan.requirements
                if item.ticker == ticker
                and item.source_year == filing_year
                and _normalized_doc_type(item.doc_type)
                == _normalized_doc_type(doc_type)
            ]
            if (
                statement_subject is None
                and len(group_requirements) == 1
                and group_requirements[0].kind == "statement"
            ):
                statement_subject = group_requirements[0].metric
                statement_type_label = group_requirements[0].metric
                preserve_all = True
            current_doc_type = _normalized_doc_type(doc_type) or ""
            group = (ticker, filing_year, current_doc_type)
            prior_payloads, usage, completed_actions = _prior_search_state(runtime)
            prior_search = group in usage["searched_groups"]
            exact_key = (
                ticker,
                requested_filing_year,
                current_doc_type,
                requested_query.strip().casefold(),
            )
            if exact_key in prior_payloads and not unresolved_requirement_ids:
                previous = prior_payloads[exact_key]
                return _json_text(
                    {
                        "ticker": ticker,
                        "filing_year": filing_year,
                        "doc_type": doc_type,
                        "already_retrieved": True,
                        "context_budget_exhausted": True,
                        "message": "This exact search already ran. Use its earlier evidence and validated facts.",
                        "source_ids": [
                            source.get("id")
                            for source in previous.get("sources", ())
                            if isinstance(source, dict) and source.get("id")
                        ],
                        "validated_facts": previous.get("validated_facts", []),
                    }
                )
            planned_ids = {item.requirement_id for item in group_requirements}
            unresolved_ids = set(unresolved_requirement_ids)
            if unresolved_ids:
                known_facts, known_sources = _facts_from_tool_messages(
                    runtime.state.get("messages", ())
                )
                known_coverage = fact_coverage(
                    [item.model_dump() for item in group_requirements],
                    list(known_facts.values()),
                    list(known_sources.values()),
                )
                already_covered = unresolved_ids.intersection(
                    known_coverage["covered_requirement_ids"]
                )
                if already_covered:
                    return _json_text(
                        {
                            "already_covered": True,
                            "coverage": known_coverage,
                            "message": "These requirements have validated facts. Reuse them instead of retrieving again.",
                        }
                    )
            if unresolved_ids - planned_ids:
                return _json_text(
                    {
                        "request_plan_mismatch": True,
                        "message": "A refinement may reference only requirements in this source group.",
                    }
                )
            if unresolved_ids & usage["refined_requirements"]:
                return _json_text(
                    {
                        "recovery_exhausted": True,
                        "missing_requirement_ids": sorted(
                            unresolved_ids & usage["refined_requirements"]
                        ),
                        "message": "Each missing requirement permits one focused recovery. Finalize with the available evidence and disclose remaining gaps.",
                    }
                )
            if prior_search and not unresolved_ids:
                return _json_text(
                    {
                        "refinement_requires_missing_requirements": True,
                        "unresolved_requirement_ids": sorted(planned_ids),
                        "message": "A source group was already retrieved. Refine only if a specific planned requirement is still missing, and pass its requirement_id.",
                    }
                )
            if not prior_search:
                # Before any evidence exists, all group requirements are unresolved.
                # This is the initial group search, regardless of supplied IDs.
                unresolved_ids = set()
                unresolved_requirement_ids = ()
            if unresolved_ids:
                group_requirements = [
                    item
                    for item in group_requirements
                    if item.requirement_id in unresolved_ids
                ]
            if not group_requirements:
                return _json_text(
                    {
                        "request_plan_mismatch": True,
                        "message": "No planned evidence requirement matches this locked source group.",
                    }
                )
            query = " ".join(
                (
                    query,
                    *(
                        " ".join(
                            (
                                item.metric
                                if not unresolved_ids or item.kind != "narrative"
                                else "",
                                item.subject or "",
                                item.reported_period or "",
                                *item.qualifiers,
                            )
                        )
                        for item in group_requirements
                    ),
                )
            )
            fact_question = _latest_user_question(runtime)
            preserve_all = preserve_all or any(
                item.kind == "statement" for item in group_requirements
            )
            groups = tuple(
                dict.fromkeys(
                    (item.ticker, item.source_year, _normalized_doc_type(item.doc_type))
                    for item in request_plan.requirements
                )
            )
            groups = groups or request_scope.retrieval_groups or scope.retrieval_groups
            group_count = max(1, len(groups))
            group_index = next(
                (
                    index
                    for index, (group_ticker, group_year, group_doc_type) in enumerate(
                        groups
                    )
                    if group_ticker == ticker
                    and group_year == filing_year
                    and (
                        group_doc_type is None
                        or _normalized_doc_type(group_doc_type) == current_doc_type
                    )
                ),
                0,
            )
            if completed_actions >= AGENT_MAX_ACTIONS:
                return _json_text(
                    {
                        "ticker": ticker,
                        "filing_year": filing_year,
                        "doc_type": doc_type,
                        "action_budget_exhausted": True,
                        "message": "The request tool-action limit is reached. Answer from the validated evidence already retrieved, or state which evidence remains unavailable.",
                    }
                )

            # Divide the first-pass budget by resolved groups, then subtract all
            # context already returned for this group before allowing refinement.
            total_parent_budget = max(MAX_CONTEXT_PARENTS, group_count)
            total_char_budget = MAX_CONTEXT_CHARS
            total_token_budget = MAX_CONTEXT_TOKENS
            parent_base, parent_extra = divmod(total_parent_budget, group_count)
            char_base, char_extra = divmod(total_char_budget, group_count)
            token_base, token_extra = divmod(total_token_budget, group_count)
            group = (ticker, filing_year, current_doc_type or "")
            parent_budget = parent_base + int(group_index < parent_extra)
            char_budget = char_base + int(group_index < char_extra)
            token_budget = token_base + int(group_index < token_extra)
            sibling_calls = _parallel_group_call_count(
                runtime,
                ticker=ticker,
                filing_year=filing_year,
                doc_type=current_doc_type or "",
                request_scope=request_scope,
            )
            if sibling_calls == 0 and not prior_search:
                return _json_text(
                    {
                        "shared_source_group_search": True,
                        "message": "The first parallel search in this source group retrieves every planned requirement. Reuse its result.",
                    }
                )
            sibling_calls = 1
            parent_budget = max(1, parent_budget // sibling_calls)
            char_budget = max(1, char_budget // sibling_calls)
            token_budget //= sibling_calls
            used_parents = usage["parents"].get(group, set())
            remaining_parent_ids = usage["complete_parents"].get(group, set())
            remaining_parents = parent_budget - len(used_parents)
            remaining_chars = char_budget - usage["chars"].get(group, 0)
            remaining_tokens = token_budget - usage["tokens"].get(group, 0)
            if (
                not prior_search
                and parent_budget > 1
                and any(item.kind == "narrative" for item in group_requirements)
            ):
                # Several independent gaps may need different parents. Reserve
                # their shares inside the same total budget, without extra rounds.
                reserve = min(
                    parent_budget - 1,
                    max(
                        1,
                        sum(item.kind == "narrative" for item in group_requirements)
                        - 1,
                    ),
                )
                remaining_parents -= reserve
                remaining_chars -= reserve * (char_budget // parent_budget)
                remaining_tokens -= reserve * (token_budget // parent_budget)
            if (
                remaining_parents <= 0
                or remaining_chars <= 0
                or remaining_tokens <= 0
            ):
                return _json_text(
                    {
                        "ticker": ticker,
                        "filing_year": filing_year,
                        "doc_type": doc_type,
                        "context_budget_exhausted": True,
                        "message": "The request evidence budget for this source group is used. Reuse the earlier evidence; do not repeat retrieval.",
                        "source_ids": sorted(
                            {
                                str(source.get("id"))
                                for payload in prior_payloads.values()
                                if str(payload.get("ticker", "")).upper() == ticker
                                and str(payload.get("filing_year", "")) == filing_year
                                and _normalized_doc_type(payload.get("doc_type"))
                                == current_doc_type
                                for source in payload.get("sources", ())
                                if isinstance(source, dict) and source.get("id")
                            }
                        ),
                    }
                )
            retrieval_limits = {
                "max_parents": remaining_parents,
                "max_chars": remaining_chars,
                "max_tokens": remaining_tokens,
                "exclude_parent_ids": frozenset(remaining_parent_ids),
            }

        direct = (
            structured_lookup.answer(statement_subject, scope, wants_complete_table=True)
            if statement_subject and structured_lookup
            else None
        )
        completeness = {
            "complete": False,
            "reason": "structured_table_not_found_or_ambiguous",
            "truncated": False,
        }
        bundle = None
        validation = None
        if direct is not None:
            source = direct.sources[0]
            context = f"[SOURCE {source['id']} | TICKER: {ticker} | FISCAL YEAR: {filing_year} | TYPE: 10K]\n{source['evidence_text']}"
            if len(context) <= retrieval_limits.get(
                "max_chars", MAX_CONTEXT_CHARS
            ) and count_tokens(context) <= retrieval_limits.get(
                "max_tokens", MAX_CONTEXT_TOKENS
            ):
                bundle = RetrievalBundle(context, direct.sources, scope, 1)
                completeness = source["table_completeness"]
            else:
                completeness = {
                    "complete": False,
                    "reason": "context_budget_exceeded",
                    "truncated": True,
                }
        if bundle is None:
            if request_scope:
                retrieval_limits["requirement_queries"] = tuple(
                    dict.fromkeys(
                        " ".join((item.retrieval_query or item.metric, *item.qualifiers))
                        for item in group_requirements
                    )
                )
                if unresolved_ids and all(
                    item.kind == "narrative" for item in group_requirements
                ):
                    retrieval_limits["requirement_queries"] = (query,)
                    if len(group_requirements) > 1:
                        feedback = {}
                        for message in reversed(runtime.state.get("messages", ())):
                            if (
                                isinstance(message, ToolMessage)
                                and message.name == "finalize_financial_answer"
                            ):
                                prior = json.loads(message.content)
                                for item in (prior.get("request_coverage") or {}).get(
                                    "assessments", []
                                ):
                                    feedback[item["requirement_id"]] = " ".join(
                                        item.get("missing_details", [])
                                    )
                                feedback.update(
                                    {
                                        key: value
                                        for key, value in prior.get(
                                            "missing_evidence", {}
                                        ).items()
                                        if not feedback.get(key)
                                    }
                                )
                                if feedback:
                                    break
                        retrieval_limits["requirement_queries"] = tuple(
                            dict.fromkeys(
                                " ".join(
                                    filter(
                                        None,
                                        [
                                            item.subject,
                                            item.retrieval_query,
                                            feedback.get(item.requirement_id)
                                            or item.metric,
                                        ],
                                    )
                                )
                                for item in group_requirements
                            )
                        )
                definitions = []
                for item in group_requirements:
                    if item.kind == "narrative" and {
                        "cost",
                        "structure",
                    }.issubset(normalize_financial_term(item.metric)):
                        label = re.search(
                            r"\bcost of [^,;]*?(?:revenues?|sales)\b",
                            item.retrieval_query or query,
                            re.I,
                        )
                        if label:
                            definitions.append(
                                " ".join(
                                    filter(None, [item.subject, label.group(), "includes"])
                                )
                            )
                retrieval_limits["requirement_queries"] = tuple(
                    dict.fromkeys(
                        [*definitions, *retrieval_limits["requirement_queries"]]
                    )
                )
            if request_scope and structured_lookup and doc_type == "10K":
                rows = [
                    row
                    for item in group_requirements
                    if item.kind == "fact"
                    for row in structured_lookup.statement_rows(
                        " ".join((item.metric, *item.qualifiers)),
                        scope,
                        value_years=tuple(
                            re.findall(r"(?:19|20)\d{2}", item.reported_period or "")
                        ),
                        qualifiers=tuple(item.qualifiers),
                        include_ambiguous=True,
                        metric=item.metric,
                    )
                ]
                retrieval_limits["preferred_parent_ids"] = tuple(
                    dict.fromkeys(row.source["parent_id"] for row in rows)
                )
                if (
                    rows
                    and all(item.kind == "fact" for item in group_requirements)
                    and callable(getattr(pipeline, "recover_table_facts", None))
                ):
                    sources = list(
                        {
                            row.source["evidence_id"]: row.source
                            for row in rows
                            if row.source["parent_id"]
                            not in retrieval_limits.get("exclude_parent_ids", ())
                        }.values()
                    )
                    sources = [
                        {**source, "id": f"S{index}"}
                        for index, source in enumerate(sources, 1)
                    ]
                    context = "\n\n".join(
                        f"[SOURCE {source['id']} | TICKER: {ticker} | FISCAL YEAR: {filing_year} | TYPE: 10K]\n{source['evidence_text']}"
                        for source in sources
                    )
                    if (
                        sources
                        and len({source["parent_id"] for source in sources})
                        <= retrieval_limits.get("max_parents", MAX_CONTEXT_PARENTS)
                        and len(context)
                        <= retrieval_limits.get("max_chars", MAX_CONTEXT_CHARS)
                        and count_tokens(context)
                        <= retrieval_limits.get("max_tokens", MAX_CONTEXT_TOKENS)
                    ):
                        requirements = tuple(
                            item.model_dump() for item in group_requirements
                        )
                        recovered = pipeline.recover_table_facts(
                            sources=sources,
                            permitted_scope=scope,
                            requirements=requirements,
                        )
                        if not fact_coverage(
                            requirements, recovered.valid_facts, sources
                        )["missing_requirement_ids"]:
                            validation = recovered
                            bundle = RetrievalBundle(
                                context,
                                sources,
                                scope,
                                len(rows),
                                covered_groups=scope.groups,
                                diagnostics={"mode": "structured_fact_lookup"},
                            )
            if bundle is None:
                bundle = retriever.retrieve(
                    query, scope, preserve_all=preserve_all, **retrieval_limits
                )
        validation = validation or (
            pipeline.run(
                question=fact_question,
                sources=bundle.sources,
                permitted_scope=scope,
                requirements=(
                    tuple(item.model_dump() for item in group_requirements)
                    if request_scope
                    else ()
                ),
            )
            if not request_scope
            or any(item.kind == "fact" for item in group_requirements)
            else FactValidationResult()
        )
        valid_facts = tuple(validation.valid_facts)

        payload = _bundle_payload(
            bundle,
            ticker=ticker,
            filing_year=filing_year,
            doc_type=doc_type,
            facts=valid_facts,
            rejected_facts=validation.rejected_facts,
        )
        if request_scope:
            previous_facts, previous_sources = _facts_from_tool_messages(
                runtime.state.get("messages", ())
            )
            all_sources = [*previous_sources.values(), *payload["sources"]]
            all_facts = [
                *previous_facts.values(),
                *(
                    ValidatedFinancialFact.model_validate(fact)
                    for fact in payload["validated_facts"]
                ),
            ]
            payload["coverage"] = fact_coverage(
                [item.model_dump() for item in request_plan.requirements],
                all_facts,
                all_sources,
            )
            payload["recovery_attempted"] = bool(unresolved_requirement_ids)
        if statement_subject:
            payload["statement_completeness"] = completeness
            payload["statement_type"] = statement_type_label or statement_subject
            if direct is not None and completeness["complete"]:
                source_id = payload["sources"][0]["id"]
                payload["statement_id"] = "T" + str(source_id)
                # Send the table once as evidence. The finalizer renders it
                # from stored context instead of duplicating Markdown in history.
                payload["statement_unit"] = (
                    direct.answer.split("\n\n")[1]
                    if len(direct.answer.split("\n\n")) > 3
                    else ""
                )
        if requested_filing_year != filing_year:
            payload["scope_adjustment"] = {
                "requested_source_year": requested_filing_year,
                "locked_source_year": filing_year,
            }
        return _json_text(payload)

    @tool(args_schema=SearchFilingsInput)
    def search_financial_documents(
        ticker: str,
        filing_year: str,
        doc_type: DocumentType,
        query: str,
        unresolved_requirement_ids: list[str] | None = None,
        *,
        runtime: ToolRuntime,
    ) -> str:
        """Search an in-scope 10-K or earnings transcript and validate cited facts.

        Use returned validated fact IDs with financial_calculator. The source
        context and source metadata are returned for evidence-grounded answers.
        """
        try:
            return search(
                ticker=ticker,
                filing_year=filing_year,
                doc_type=doc_type,
                query=query,
                fact_question=_latest_user_question(runtime) or query,
                unresolved_requirement_ids=tuple(unresolved_requirement_ids or ()),
                runtime=runtime,
            )
        except Exception as error:
            return _json_text(tool_error_response("Document search", error))

    @tool("financial_calculator", args_schema=CalculatorInput)
    def financial_calculator_tool(
        *,
        fact_id_1: str | None = None,
        fact_id_2: str | None = None,
        fact_ids: list[str] | None = None,
        operation: CalculationOperationName,
        periods: int | None = None,
        decimal_places: int | None = None,
        runtime: ToolRuntime,
        enforce_action_budget: bool = True,
    ) -> str:
        """Calculate from validated facts returned earlier in this conversation."""
        input_fact_ids = (
            tuple(fact_ids)
            if fact_ids is not None
            else ((fact_id_1,) + ((fact_id_2,) if fact_id_2 is not None else ()))
        )
        requested_fact_ids = input_fact_ids
        request_plan = None
        if _locked_scope_from_runtime(runtime) is not None:
            request_plan = _request_plan_from_runtime(runtime)
            if request_plan is None:
                return _json_text(
                    {
                        "request_plan_required": True,
                        "message": "Validate the request plan before calculating.",
                    }
                )
        if len(set(input_fact_ids)) != len(input_fact_ids):
            return _json_text(
                {
                    "calculation_skipped": True,
                    "operation": operation,
                    "requested_fact_ids": list(input_fact_ids),
                    "instruction": (
                        "No calculation was performed because the same fact was "
                        "supplied more than once. Use distinct validated facts for "
                        "different periods, or cite a rate directly reported by the source."
                    ),
                }
            )
        _, _, completed_actions = _prior_search_state(runtime)
        if enforce_action_budget and completed_actions >= AGENT_MAX_ACTIONS:
            return _json_text(
                {
                    "action_budget_exhausted": True,
                    "message": "The request tool-action limit is reached. Answer only from calculations already returned and state any unavailable result.",
                }
            )
        available_facts, source_metadata = _facts_from_tool_messages(
            runtime.state.get("messages", ())
        )
        missing = [
            fact_id for fact_id in input_fact_ids if fact_id not in available_facts
        ]
        if missing:
            return _json_text(
                {
                    "error": "Unknown or unvalidated fact IDs.",
                    "error_code": "invalid_fact_reference",
                    "error_type": "ValueError",
                    "requested_fact_ids": list(input_fact_ids),
                    "missing_fact_ids": missing,
                    "operation": operation,
                    "retryable": False,
                    "available_validated_facts": _fact_summaries(available_facts),
                }
            )

        try:
            request = CalculationRequest(
                operation=operation,
                input_fact_ids=input_fact_ids,
                periods=periods,
                decimal_places=decimal_places,
            )
        except ValueError as error:
            return _json_text(
                {
                    "error": str(error),
                    "error_code": "invalid_calculation",
                    "error_type": type(error).__name__,
                    "error_detail": " ".join(str(error).split())[:240],
                    "operation": operation,
                    "requested_fact_ids": list(input_fact_ids),
                    "retryable": False,
                    "available_validated_facts": _fact_summaries(available_facts),
                }
            )
        if request_plan is not None:
            facts = [available_facts[fact_id] for fact_id in input_fact_ids]
            bindings = fact_coverage(
                [item.model_dump() for item in request_plan.requirements],
                facts,
                list(source_metadata.values()),
            )["fact_ids_by_requirement"]
            matches = [
                calculation
                for calculation in request_plan.calculations
                if calculation.operation == operation
                and len(calculation.input_requirement_ids) == len(input_fact_ids)
                and calculation.periods == periods
                and all(
                    len(bindings[key]) == 1
                    for key in calculation.input_requirement_ids
                )
                and {bindings[key][0] for key in calculation.input_requirement_ids}
                == set(input_fact_ids)
            ]
            if len(matches) != 1:
                return _json_text(
                    {
                        "error": "This operation does not match a calculation in the validated request plan.",
                        "error_code": "unplanned_calculation",
                        "retryable": False,
                        "operation": operation,
                    }
                )
            planned = matches[0]
            input_fact_ids = tuple(
                bindings[key][0] for key in planned.input_requirement_ids
            )
            request = request.model_copy(
                update={
                    "input_fact_ids": input_fact_ids,
                    "decimal_places": (
                        planned.decimal_places
                        if planned.decimal_places is not None
                        else request.decimal_places
                    ),
                }
            )
        inputs = {fact_id: available_facts[fact_id] for fact_id in input_fact_ids}
        try:
            result = calculator.calculate(request, inputs)
        except ValueError as error:
            return _json_text(
                {
                    "error": str(error),
                    "error_code": "calculation_rejected",
                    "error_type": type(error).__name__,
                    "error_detail": " ".join(str(error).split())[:240],
                    "operation": operation,
                    "requested_fact_ids": list(input_fact_ids),
                    "retryable": False,
                    "available_validated_facts": _fact_summaries(available_facts),
                }
            )
        except Exception as error:
            return _json_text(tool_error_response("Financial calculation", error))
        return _json_text(
            {
                "operation": result.operation.value,
                "formula": result.formula,
                "substituted_formula": result.substituted_formula,
                "result": str(result.result),
                "result_unit": result.result_unit,
                "currency": result.currency,
                "scale": result.scale,
                "input_fact_ids": list(result.input_fact_ids),
                "requested_fact_ids": list(requested_fact_ids),
                "input_order_adjusted": requested_fact_ids != input_fact_ids,
                "source_ids": list(result.source_ids),
                "calculation_id": "C"
                + hashlib.blake2b(
                    _json_text(
                        [operation, input_fact_ids, periods, request.decimal_places]
                    ).encode(),
                    digest_size=8,
                ).hexdigest(),
                "periods": periods,
                "decimal_places": request.decimal_places,
                "planned_input_requirement_ids": (
                    planned.input_requirement_ids if request_plan is not None else []
                ),
            }
        )

    @tool(args_schema=StatementLookupInput)
    def get_financial_statement(
        ticker: str,
        filing_year: str,
        statement_type: str,
        unresolved_requirement_ids: list[str] | None = None,
        *,
        runtime: ToolRuntime,
    ) -> str:
        """Retrieve an explicitly requested complete 10-K table or schedule."""
        request_plan = _request_plan_from_runtime(runtime)
        if request_plan is not None:
            group_requirements = [
                item
                for item in request_plan.requirements
                if item.ticker == ticker
                and item.source_year == filing_year
                and _normalized_doc_type(item.doc_type) == "10K"
            ]
            if group_requirements and not any(
                item.kind == "statement" for item in group_requirements
            ):
                return _json_text(
                    {
                        "request_plan_mismatch": True,
                        "required_tool": "search_financial_documents",
                        "message": (
                            "This source group requests scalar facts or narrative evidence, "
                            "not a complete source table. Search the planned metric instead."
                        ),
                    }
                )
        query = statement_type.replace("_", " ")
        statement_question = (
            f"Extract the reported rows and values from the {statement_type.replace('_', ' ')} "
            f"in the source {filing_year} 10-K. Preserve every presented period column "
            "and value; do not calculate."
        )
        try:
            result = search(
                ticker=ticker,
                filing_year=filing_year,
                doc_type="10K",
                query=query,
                fact_question=statement_question,
                preserve_all=True,
                statement_subject=statement_type.replace("_", " "),
                unresolved_requirement_ids=tuple(unresolved_requirement_ids or ()),
                runtime=runtime,
            )
        except Exception as error:
            return _json_text(
                {
                    **tool_error_response("Statement lookup", error),
                    "statement_type": statement_type,
                }
            )
        payload = json.loads(result)
        payload["statement_type"] = statement_type
        return _json_text(payload)

    @tool(
        "finalize_financial_answer",
        args_schema=EvidenceFinalizationInput
        if plan_builder is not None
        else FinalAnswerInput,
    )
    def finalize_financial_answer(
        answers: list[RequirementAnswer] | None = None,
        calculation_ids: list[str] | None = None,
        *,
        runtime: ToolRuntime,
        ready: bool = True,
    ) -> str:
        """Validate complete plan coverage and render supported values. Final tool: one repair allowed."""
        payloads = []
        for message in runtime.state.get("messages", ()):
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
            if name and isinstance(content, str):
                try:
                    payloads.append((name, json.loads(content)))
                except json.JSONDecodeError:
                    continue
        finals = [
            payload
            for name, payload in payloads
            if name == "finalize_financial_answer" and isinstance(payload, dict)
        ]
        attempts = max(
            (payload.get("final_answer_attempts", 0) for payload in finals), default=0
        )
        recovery_requested = any(payload.get("recovery_required") for payload in finals)
        automatic_results = []
        resolved, selection_revision = [], ""
        try:
            if attempts >= 2:
                raise ValueError("The answer validation repair is exhausted.")
            plan = _request_plan_from_runtime(runtime)
            if plan is None or plan.clarification:
                raise ValueError("Validate a request plan before finalizing an answer.")
            facts, sources = _facts_from_tool_messages(
                runtime.state.get("messages", ())
            )
            coverage = fact_coverage(
                [item.model_dump() for item in plan.requirements],
                list(facts.values()),
                list(sources.values()),
            )
            _, usage, completed_actions = _prior_search_state(runtime)
            recoverable = (
                set(coverage["missing_requirement_ids"])
                - usage["refined_requirements"]
            )
            if (
                not recovery_requested
                and recoverable
                and completed_actions < AGENT_MAX_ACTIONS
                and sum(usage["tokens"].values()) < MAX_CONTEXT_TOKENS
            ):
                return _json_text(
                    {
                        "answer_validated": False,
                        "recovery_required": True,
                        "final_answer_attempts": attempts,
                        "missing_requirement_ids": sorted(recoverable),
                        "coverage": coverage,
                        "instruction": "Retrieve these missing facts once per source group, using their exact metrics and reported periods as query and their IDs as unresolved_requirement_ids. Then finalize. Do not substitute another table measure or finalize before this bounded recovery.",
                    }
                )
            calculations = {}
            for name, payload in payloads:
                if isinstance(payload, dict):
                    prior_results = (
                        [payload]
                        if name == "financial_calculator"
                        else payload.get("automatic_calculator_results", [])
                    )
                    for prior in prior_results:
                        if prior.get("calculation_id"):
                            calculations[prior["calculation_id"]] = prior
            statements = {
                payload["statement_id"]: payload
                for _, payload in payloads
                if isinstance(payload, dict) and payload.get("statement_id")
            }
            selections = {
                item.requirement_id: item
                for item in map(RequirementAnswer.model_validate, answers or [])
            }
            selection_revision = hashlib.sha256(
                _json_text([plan.model_dump(), sources]).encode()
            ).hexdigest()
            for payload in finals:
                if payload.get("selection_revision") == selection_revision:
                    for item in payload.get("selected_answers", []):
                        selections.setdefault(
                            item["requirement_id"],
                            RequirementAnswer.model_validate(item),
                        )
                for item in payload.get("verified_answers", []):
                    selections.setdefault(
                        item["requirement_id"], RequirementAnswer.model_validate(item)
                    )
            resolved = resolve_evidence_answers(
                {
                    **plan.model_dump(),
                    "question": _latest_user_question(runtime),
                    "retained_answers": [
                        item
                        for item in (
                            finals[-1].get("retained_answers", []) if finals else []
                        )
                        if item["requirement_id"] not in selections
                    ],
                    "verification_feedback": [
                        payload["validation_error"]
                        for name, payload in payloads
                        if name == "finalize_financial_answer"
                        and isinstance(payload, dict)
                        and payload.get("validation_error")
                    ],
                },
                list(selections.values()),
                facts,
                sources,
                statements,
            )
            selected_ids = {answer.requirement_id: answer.fact_ids for answer in resolved}
            for planned in plan.calculations:
                completed = any(
                    result.get("planned_input_requirement_ids")
                    == planned.input_requirement_ids
                    and result.get("operation") == planned.operation
                    and result.get("periods") == planned.periods
                    and result.get("decimal_places") == planned.decimal_places
                    for result in calculations.values()
                )
                if not completed and all(
                    selected_ids[key] for key in planned.input_requirement_ids
                ):
                    result = json.loads(
                        financial_calculator_tool.func(
                            fact_ids=[
                                selected_ids[key][0]
                                for key in planned.input_requirement_ids
                            ],
                            operation=planned.operation,
                            periods=planned.periods,
                            decimal_places=planned.decimal_places,
                            runtime=runtime,
                            enforce_action_budget=False,
                        )
                    )
                    automatic_results.append(result)
                    if result.get("calculation_id"):
                        calculations[result["calculation_id"]] = result
            if not calculation_ids:
                calculation_ids = []
                for planned in plan.calculations:
                    match = next(
                        (
                            key
                            for key, result in reversed(tuple(calculations.items()))
                            if result.get("planned_input_requirement_ids")
                            == planned.input_requirement_ids
                            and result.get("operation") == planned.operation
                            and result.get("periods") == planned.periods
                            and all(
                                fact_id in selected_ids[requirement_id]
                                for fact_id, requirement_id in zip(
                                    result["input_fact_ids"],
                                    planned.input_requirement_ids,
                                    strict=False,
                                )
                            )
                        ),
                        None,
                    )
                    if match is not None:
                        calculation_ids.append(match)
            result = render_evidence_answer(
                {
                    **plan.model_dump(),
                    "question": _latest_user_question(runtime),
                    "prior_audit": finals[-1].get("request_coverage")
                    if finals
                    else None,
                    "audit_fingerprints": finals[-1].get("audit_fingerprints", {})
                    if finals
                    else {},
                },
                resolved,
                calculation_ids or [],
                facts,
                sources,
                calculations,
                statements,
            )
            missing = set(result["missing_requirement_ids"])
            if missing == {"synthesis"} and attempts == 0:
                return _json_text(
                    {
                        **result,
                        "answer_validated": False,
                        "final_answer_attempts": attempts + 1,
                        "automatic_calculator_results": automatic_results,
                        "validation_error": _json_text(result["request_coverage"]),
                        "instruction": "Repair the interpretation once from retained verified observations. All source requirements are covered; no further search is needed.",
                    }
                )
            recoverable = (
                missing & {item.requirement_id for item in plan.requirements}
            ) - usage["refined_requirements"]
            if (
                not recovery_requested
                and recoverable
                and completed_actions < AGENT_MAX_ACTIONS
                and sum(usage["tokens"].values()) < MAX_CONTEXT_TOKENS
            ):
                return _json_text(
                    {
                        **result,
                        "answer_validated": False,
                        "recovery_required": True,
                        "missing_requirement_ids": sorted(recoverable),
                        "final_answer_attempts": attempts + 1,
                        "automatic_calculator_results": automatic_results,
                        "validation_error": _json_text(result["request_coverage"]),
                        "instruction": "Retrieve only these unresolved observations once, then rebuild the answer from retained evidence. Preserve verified parts and original scope.",
                    }
                )
            result["final_answer_attempts"] = attempts + 1
            result["automatic_calculator_results"] = automatic_results
            return _json_text(result)
        except (ValueError, KeyError) as error:
            return _json_text(
                {
                    "answer_validated": False,
                    "validation_error": str(error),
                    "automatic_calculator_results": automatic_results,
                    "final_answer_attempts": attempts + 1,
                    "selected_answers": [item.model_dump() for item in resolved],
                    "selection_revision": selection_revision,
                    "final_answer_attempt_exhausted": attempts >= 1,
                    "instruction": "Numeric coverage is automatic: omit numeric summaries and extra requirement entries. Select matching fact IDs only to resolve ambiguity; supply narrative quotes or statement IDs for those requirements. Repair once; never invent evidence.",
                }
            )
        except Exception as error:
            return _json_text(tool_error_response("Answer verification", error))

    return [
        plan_financial_request,
        search_financial_documents,
        financial_calculator_tool,
        get_financial_statement,
        finalize_financial_answer,
    ]
