"""Strict Pydantic input and planning schemas for FinRAG agent tools."""

from __future__ import annotations

import re
from typing import Literal, get_args

from langchain.tools import ToolRuntime
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.financial.calculator import CalculationRequest
from src.financial.metric_terms import (
    canonicalize_financial_metric,
    normalize_financial_term,
)
from src.financial.models import ValueType
from src.generation.evidence_answer import RequirementAnswer
from src.retrieval.structured_lookup import StructuredDocumentLookup
from src.schemas import Scope

DocumentType = Literal["10K", "TRANSCRIPT"]
StatementType = Literal[
    "income_statement",
    "balance_sheet",
    "cash_flow_statement",
]
CalculationOperationName = Literal[
    "absolute_change",
    "percentage_change",
    "percentage_point_change",
    "basis_point_change",
    "difference",
    "ratio",
    "percentage_of",
    "sum",
    "product",
    "cagr",
    "absolute_value",
    "percent_complement",
]

TICKER_RE = re.compile(r"^[A-Z0-9.]{1,10}$")
YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")


def _normalized_doc_type(value: str | None) -> str | None:
    if value is None:
        return None
    return value.upper().replace("-", "")


def _scope_doc_types(scope: Scope) -> frozenset[str]:
    if scope.required_doc_types:
        return frozenset(
            value.upper().replace("-", "") for value in scope.required_doc_types
        )
    if scope.doc_type:
        return frozenset({_normalized_doc_type(scope.doc_type) or ""})
    return frozenset({"10K", "TRANSCRIPT"})


class StrictToolInput(BaseModel):
    """Base schema: reject extra keys and Pydantic's normal type coercions."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        str_strip_whitespace=True,
    )

    @model_validator(mode="before")
    @classmethod
    def omit_injected_runtime_during_schema_validation(cls, value: object) -> object:
        """Keep LangGraph's injected runtime out of the strict public schema.

        LangChain validates the raw tool arguments before forwarding injected
        arguments to the Python function. Remove only an actual ToolRuntime
        object for that validation; unexpected user-supplied keys remain errors.
        """
        if isinstance(value, dict) and isinstance(value.get("runtime"), ToolRuntime):
            value = dict(value)
            value.pop("runtime")
        return value


class SearchFilingsInput(StrictToolInput):
    ticker: str = Field(min_length=1, max_length=10)
    filing_year: str = Field(
        pattern=r"^(?:19|20)\d{2}$",
        description=(
            "Fiscal year of the source filing or transcript. A comparative value "
            "inside that source may have a different reported period."
        ),
    )
    doc_type: DocumentType
    query: str = Field(min_length=3, max_length=6_000)
    unresolved_requirement_ids: list[str] = Field(
        default_factory=list,
        max_length=40,
        description="Planned requirement IDs that the previous result did not satisfy; omit on the first search.",
    )

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("ticker must be a string")
        ticker = value.strip().upper()
        if not TICKER_RE.fullmatch(ticker):
            raise ValueError("ticker must be a valid symbol")
        return ticker

    @field_validator("filing_year", mode="before")
    @classmethod
    def validate_filing_year(cls, value: object) -> str:
        if not isinstance(value, str) or not YEAR_RE.fullmatch(value.strip()):
            raise ValueError(
                "filing_year must be a four-digit year from 1900 through 2099"
            )
        return value.strip()

    @field_validator("doc_type", mode="before")
    @classmethod
    def normalize_doc_type(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("doc_type must be a string")
        doc_type = value.strip().upper().replace("-", "")
        if doc_type not in {"10K", "TRANSCRIPT"}:
            raise ValueError("doc_type must be 10K or TRANSCRIPT")
        return doc_type


class PlannedRequirement(StrictToolInput):
    object_id: str | None = Field(
        default=None,
        pattern=r"^o[1-9][0-9]*$",
        description="Reference the actual user-requested object; rows and columns of one source table share its object ID.",
    )
    subject: str | None = Field(
        default=None,
        min_length=1,
        max_length=160,
        description="Resolved asset/business/product scope shared with related observations; null for company-wide metrics. Observations such as backlog or guidance are not business subjects.",
    )
    requirement_id: str = Field(
        pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,31}$",
        description="Short unique ID such as r1 or r2. Each company/period/metric/qualifier requirement needs its own ID; do not encode long metric names.",
    )
    ticker: str = Field(min_length=1, max_length=10)
    source_year: str = Field(pattern=r"^(?:19|20)\d{2}$")
    doc_type: DocumentType
    kind: Literal["fact", "narrative", "statement"] = Field(
        default="fact",
        description="Classify the user request first: narrative for reported changes, lists, status or explanations; fact for a single numeric value or calculator operand; statement for ANY explicitly requested source table, including primary statements, footnote tables and schedules. Preserve its requested title/subject and qualifiers. An explanation or value found in a table is not a request for the full table.",
    )
    reported_period: str | None = Field(
        default=None,
        max_length=80,
        description="Required for numeric facts: reported fiscal period WITH year, e.g. FY2025 or Q4 2025. A source_year does not replace this field; use the period stated in the question.",
    )
    metric: str = Field(
        min_length=2,
        max_length=240,
        description="One requested financial/product subject, retaining business/segment context. Do not prefix company, source or year (separate typed fields); retain names belonging to an actual product/segment. Independently requested observations need separate requirements.",
    )
    retrieval_query: str | None = Field(
        default=None,
        max_length=240,
        description="Concise search terms expressing the actual requested relationship in source terminology. Expand abstract concepts into their economic meaning: productive investment needs concern capital expenditures/assets/capacity, whereas funding concerns liquidity/financing. Preserve business context; do not supply an answer or guess values.",
    )
    evidence_question: str | None = Field(
        default=None,
        max_length=500,
        description="Standalone question for this requirement, preserving yes/no polarity and every requested detail. It must ask only what this source can establish, not the entire multi-source question.",
    )
    qualifiers: list[str] = Field(
        default_factory=list,
        max_length=12,
        description="Evidence qualifiers such as geography, business/product scope, segment or accounting basis. Inherit the original business/product subject in later clauses even when the source year changes. Put dates and periods in reported_period, not qualifiers.",
    )
    value_type: ValueType | None = Field(
        default=None,
        description="Type when explicit in the question: currency, percent, basis_points, per_share, ratio, count, or number. Leave null if units are ambiguous; retrieved evidence establishes the type. Never infer percent just from 'margin'. Amounts and growth rates are distinct quantities.",
    )

    @field_validator("metric", mode="before")
    @classmethod
    def canonicalize_metric(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        return canonicalize_financial_metric(value)

    @field_validator("qualifiers")
    @classmethod
    def separate_period_qualifiers(cls, values):
        # Reported periods already have a typed field. A transition phrase is
        # not an accounting/geographic condition that must occur in a table row.
        return [
            value
            for value in values
            if re.sub(
                r"\b(?:from|to|through|between|and|in|as|of|at|end|ended|fiscal|calendar|year|years|quarter|annual|FY\s*\d{4}|Q[1-4]|(?:19|20)\d{2})\b|[\s,./-]",
                "",
                value,
                flags=re.I,
            )
        ]

    @model_validator(mode="after")
    def remove_non_evidence_qualifiers(self) -> PlannedRequirement:
        """Keep business/accounting constraints, not output-format instructions."""
        metric_terms = normalize_financial_term(self.metric)
        presentation_terms = {
            "amount",
            "balance",
            "citation",
            "currency",
            "date",
            "document",
            "filing",
            "period",
            "report",
            "scale",
            "sheet",
            "source",
            "unit",
            "value",
        }
        qualifiers = []
        for value in self.qualifiers:
            if re.match(
                r"^(?:currency|scale|units?|balance[- ]sheet date|reported period|"
                r"source(?: document| filing)?|citation)\s*:",
                value.strip(),
                flags=re.I,
            ):
                continue
            terms = normalize_financial_term(value)
            terms -= set(
                re.findall(
                    r"\b(?:19|20)\d{2}\b|\b(?:january|february|march|april|may|june|july|"
                    r"august|september|october|november|december)\b|\b\d{1,2}\b",
                    value.casefold(),
                )
            )
            if (
                not terms
                or terms.issubset(metric_terms)
                or terms.issubset(presentation_terms)
            ):
                continue
            qualifiers.append(value)
        object.__setattr__(self, "qualifiers", list(dict.fromkeys(qualifiers)))
        if (
            "earnings per share" in self.metric.casefold()
            and not normalize_financial_term(self.metric).intersection(
                {"change", "decrease", "growth", "increase", "rate"}
            )
        ):
            object.__setattr__(self, "value_type", ValueType.PER_SHARE)
        if re.fullmatch(r"(?:total\s+)?gross\s+profit", self.metric, re.I):
            object.__setattr__(self, "value_type", ValueType.CURRENCY)
        return self

    @field_validator("value_type", mode="before")
    @classmethod
    def normalize_value_type(cls, value):
        if isinstance(value, str) and value.strip().casefold() in {"", "null", "none"}:
            return None
        return ValueType(value) if isinstance(value, str) else value

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_plan_ticker(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("ticker must be a string")
        ticker = value.strip().upper()
        if not TICKER_RE.fullmatch(ticker):
            raise ValueError("ticker must be a valid symbol")
        return ticker

    @field_validator("source_year", mode="before")
    @classmethod
    def validate_plan_year(cls, value: object) -> str:
        if not isinstance(value, str) or not YEAR_RE.fullmatch(value.strip()):
            raise ValueError("source_year must be a four-digit year")
        return value.strip()


class PlannedCalculation(StrictToolInput):
    object_id: str | None = Field(
        default=None,
        pattern=r"^o[1-9][0-9]*$",
        description="The requested calculation output this formula produces.",
    )
    operation: CalculationOperationName = Field(
        description="percentage_of means X as a percentage of Y (numerator then denominator, same period allowed); ratio divides X by Y. difference subtracts second from first. absolute_change, percentage_change and CAGR take earlier then later. All binary operations require two distinct requirement IDs."
    )
    input_requirement_ids: list[str] = Field(
        min_length=1,
        max_length=20,
        description="Ordered distinct requirement IDs already in requirements. Temporal binary changes need two separately planned reported-period facts.",
    )
    periods: int | None = Field(default=None, gt=0)
    decimal_places: int | None = Field(
        default=None,
        ge=0,
        le=12,
        description="Requested rounding for the calculated result; null when not specified.",
    )

    @model_validator(mode="after")
    def validate_formula_shape(self) -> PlannedCalculation:
        if len(set(self.input_requirement_ids)) != len(self.input_requirement_ids):
            raise ValueError("A calculation must reference distinct requirements.")
        try:
            CalculationRequest(
                operation=self.operation,
                input_fact_ids=tuple(self.input_requirement_ids),
                periods=self.periods,
                decimal_places=self.decimal_places,
            )
        except ValueError as error:
            raise ValueError(str(error)) from error
        return self


class RequestedObject(StrictToolInput):
    """One requested output, distinct from its supporting evidence inputs."""

    object_id: str = Field(pattern=r"^o[1-9][0-9]*$")
    quote: str = Field(
        min_length=3,
        max_length=1000,
        description="Minimal exact original request phrase asking for this output. Units, scale and citations belong to a scalar, not a separate explanation. Preserve explicitly requested explanations as distinct outputs.",
    )
    kind: Literal["fact", "narrative", "statement", "calculation"] = Field(
        description="A scalar, explanation/list, source table, or derived result. A category breakdown is a table/list, not a single aggregate fact. Calculate/compute requests require calculation outputs with explicit operands."
    )
    subject: str = Field(
        min_length=2,
        max_length=240,
        description="Name the requested OUTPUT: its specific metric, explanation/list topic, table title with grouping dimensions, or calculated result. Preserve the distinction between a metric and an explanation about it. A company name or underlying business alone is not an output label.",
    )
    reported_period: str | None = Field(default=None, max_length=80)
    calculation: PlannedCalculation | None = Field(
        default=None,
        description="For a calculation output, supply its operation and numeric requirement IDs, including ratios/margins and growth percentages. Null for source-reported facts, lists and tables.",
    )


class RequestPlanInput(StrictToolInput):
    requested_objects: list[RequestedObject] = Field(
        default_factory=list, max_length=40
    )
    calculation_intent: str | None = Field(
        default=None,
        max_length=600,
        description="First distinguish source-reported observations/changes from NEW arithmetic requested by the user. Identify only the clauses requiring derived results and their operands; otherwise say no new arithmetic is requested. Stating values does not require absolute_value. Do not infer units before evidence.",
    )
    narrative_subject: str | None = Field(
        default=None,
        min_length=2,
        max_length=160,
        description="ONLY the shared business/product noun phrase for a coherent narrative comparison. Exclude company, dates and requested actions such as commentary, outlook or deployment. Later clauses inherit this subject unless explicitly changed. Null for independent topics or purely numeric requests; never copy a whole requirement here.",
    )
    requirements: list[PlannedRequirement] = Field(
        default_factory=list, max_length=40
    )
    calculations: list[PlannedCalculation] = Field(
        default_factory=list,
        max_length=20,
        description="Only NEW arithmetic requested in calculation_intent, using the declared numeric requirement IDs. Source-reported changes and stating values require no calculations. Include every requested difference, ratio or computed change, with compatible evidence-backed operands.",
    )
    synthesis: str | None = Field(
        default=None,
        max_length=500,
        description="Requested QUALITATIVE interpretation across the evidence, if any. Null for arithmetic-only requests and tables of values; calculations already produce results and formulas. Preserve a requested trend explanation or qualitative comparison, not a separate source fact.",
    )
    clarification: str | None = Field(
        default=None,
        max_length=500,
        description="Null for a resolved request. Only ask for a missing user parameter; never place caveats, the original research question, or a requested synthesis here.",
    )

    @model_validator(mode="after")
    def validate_plan_references(self) -> RequestPlanInput:
        ids = [item.requirement_id for item in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("requirement_id values must be unique.")
        outputs = {item.object_id: item for item in self.requested_objects}
        if len(outputs) != len(self.requested_objects):
            raise ValueError("Requested output IDs must be unique.")
        if outputs and any(item.object_id not in outputs for item in self.requirements):
            raise ValueError(
                "Every evidence requirement must reference an actual requested object."
            )
        if not self.clarification and not self.requirements:
            raise ValueError("A plan needs requested evidence requirements.")
        unknown = {
            requirement_id
            for calculation in self.calculations
            for requirement_id in calculation.input_requirement_ids
            if requirement_id not in set(ids)
        }
        if unknown:
            raise ValueError(
                "Calculations reference unknown requirements: "
                + ", ".join(sorted(unknown))
            )
        calculation_inputs = {
            requirement_id
            for calculation in self.calculations
            for requirement_id in calculation.input_requirement_ids
        }
        if calculation_inputs:
            object.__setattr__(
                self,
                "requirements",
                [
                    item.model_copy(update={"kind": "fact"})
                    if item.requirement_id in calculation_inputs
                    else item
                    for item in self.requirements
                ],
            )
        canonical, aliases, requirements = {}, {}, []
        for item in self.requirements:
            if (
                item.object_id in outputs
                and outputs[item.object_id].kind == "calculation"
                and item.requirement_id not in calculation_inputs
            ):
                continue  # The formula supplies this output; retrieve only its operands.
            key = (
                item.object_id,
                item.subject,
                item.ticker,
                item.source_year,
                item.doc_type,
                item.kind,
                item.reported_period,
                None
                if item.object_id in outputs and outputs[item.object_id].kind == "fact"
                else item.metric.casefold(),
                tuple(sorted(item.qualifiers)),
                item.value_type,
                item.evidence_question if item.kind != "fact" else None,
            )
            if key in canonical:
                aliases[item.requirement_id] = canonical[key]
            else:
                canonical[key] = item.requirement_id
                requirements.append(item)
        object.__setattr__(self, "requirements", requirements)
        object.__setattr__(
            self,
            "calculations",
            [
                item.model_copy(
                    update={
                        "input_requirement_ids": [
                            aliases.get(key, key) for key in item.input_requirement_ids
                        ]
                    }
                )
                for item in self.calculations
            ],
        )
        by_id = {item.requirement_id: item for item in self.requirements}
        if any(
            by_id[key].kind != "fact"
            for calculation in self.calculations
            for key in calculation.input_requirement_ids
        ):
            raise ValueError(
                "Calculation inputs must reference numeric fact requirements."
            )
        for calculation in self.calculations:
            if outputs and calculation.object_id not in outputs:
                raise ValueError(
                    "Every formula must reference its requested calculation output."
                )
            if outputs and outputs[calculation.object_id].kind != "calculation":
                raise ValueError(
                    "A derived output is a calculation, not a separately reported fact."
                )
            if outputs and any(
                by_id[key].object_id == calculation.object_id
                and normalize_financial_term(by_id[key].metric)
                == normalize_financial_term(outputs[calculation.object_id].subject)
                for key in calculation.input_requirement_ids
            ):
                raise ValueError(
                    "A calculation cannot depend on its own result. Plan its reported operands instead."
                )
            types = {
                by_id[key].value_type
                for key in calculation.input_requirement_ids
                if by_id[key].value_type is not None
            }
            if (
                calculation.operation
                not in {"product", "absolute_value", "percent_complement"}
                and len(types) > 1
            ):
                raise ValueError(
                    "Calculation operands must describe compatible quantity types; do not compare a monetary amount with a percentage. "
                    "Temporal changes need the metric's earlier and later values, not an amount paired with a change rate."
                )
            if (
                calculation.operation
                in {"absolute_change", "percentage_change", "cagr"}
                and len(
                    {by_id[key].ticker for key in calculation.input_requirement_ids}
                )
                > 1
            ):
                raise ValueError(
                    "Temporal changes require one company; use difference for a cross-company subtraction."
                )
        if not self.clarification and any(
            len(
                set(
                    re.findall(
                        r"(?<!\d)(?:19|20)\d{2}(?!\d)",
                        item.reported_period or "",
                    )
                )
            )
            != 1
            for item in self.requirements
            if item.kind == "fact"
        ):
            raise ValueError(
                "Numeric requirements must specify one reported period with its fiscal year. Split multiple reported years into separate facts."
            )
        ordered_calculations = list(self.calculations)
        for index, calculation in enumerate(self.calculations):
            if calculation.operation in {
                "absolute_change",
                "percentage_change",
                "percentage_point_change",
                "basis_point_change",
                "cagr",
            }:
                if len(
                    {
                        by_id[key].reported_period
                        for key in calculation.input_requirement_ids
                    }
                ) != len(calculation.input_requirement_ids):
                    raise ValueError(
                        "Temporal calculations require separate earlier and later reported-period facts. Plan their actual metric values, not the computed changes as inputs."
                    )
                period_order = {}
                for key in calculation.input_requirement_ids:
                    reported = by_id[key].reported_period or ""
                    year = re.search(r"(?:19|20)\d{2}", reported)
                    quarter = re.search(r"\bQ([1-4])\b", reported, re.I)
                    if not year:
                        break
                    period_order[key] = (
                        int(year.group()),
                        int(quarter.group(1)) if quarter else 4,
                    )
                if len(period_order) == len(calculation.input_requirement_ids):
                    ordered_calculations[index] = calculation.model_copy(
                        update={
                            "input_requirement_ids": sorted(
                                calculation.input_requirement_ids, key=period_order.get
                            )
                        }
                    )
        object.__setattr__(
            self,
            "calculations",
            list(
                {
                    (
                        item.operation,
                        tuple(item.input_requirement_ids),
                        item.periods,
                        item.decimal_places,
                    ): item
                    for item in ordered_calculations
                }.values()
            ),
        )
        for output in self.requested_objects:
            if output.kind == "calculation":
                if not any(
                    item.object_id == output.object_id for item in self.calculations
                ):
                    raise ValueError(
                        f"Requested calculation {output.subject!r} needs a formula and numeric operands."
                    )
            elif not any(
                item.object_id == output.object_id and item.kind == output.kind
                for item in self.requirements
            ):
                raise ValueError(
                    f"Requested output {output.subject!r} is missing from the evidence plan."
                )
        return self

    def validate_scope(
        self, scope: Scope, *, bind_single_source: bool = False
    ) -> RequestPlanInput:
        """Use one source-scope invariant during planning and tool execution."""
        if self.clarification:
            return self
        if any(
            item.kind == "statement" and item.doc_type != "10K"
            for item in self.requirements
        ):
            raise ValueError(
                "The source-table tool supports 10-K tables. Transcript observations need fact or narrative requirements, not a financial-statement lookup."
            )
        requirements = []
        for item in self.requirements:
            years = {
                year
                for ticker, year, document_type in scope.retrieval_groups
                if ticker == item.ticker
                and (document_type is None or document_type == item.doc_type)
            }
            requirements.append(
                item.model_copy(update={"source_year": next(iter(years))})
                if bind_single_source
                and len(years) == 1
                and item.source_year not in years
                else item
            )
        plan = self.model_copy(update={"requirements": requirements})
        represented = {
            (item.ticker, item.source_year, item.doc_type) for item in plan.requirements
        }
        allowed = {
            (ticker, year, document_type)
            for ticker, year in scope.groups
            for document_type in _scope_doc_types(scope)
        }
        if not represented.issubset(allowed):
            raise ValueError(
                "The request plan exceeds the locked source scope. Source years must come from the locked groups; reported-period years can differ."
            )
        if {(ticker, year) for ticker, year, _ in represented} != set(scope.groups):
            raise ValueError(
                "The plan must include a requirement for every locked company and source year."
            )
        if (scope.doc_type or scope.required_doc_types) and represented != {
            (ticker, year, _normalized_doc_type(document_type) or "")
            for ticker, year, document_type in scope.retrieval_groups
        }:
            raise ValueError(
                "The plan must include a requirement for every locked source group."
            )
        return plan


class FinalAnswerInput(StrictToolInput):
    # Unknown presentation fields cannot influence values rendered from state.
    # Search and calculator inputs retain strict rejection of extra arguments.
    model_config = ConfigDict(extra="ignore", strict=True)
    answers: list[RequirementAnswer] = Field(
        default_factory=list,
        max_length=40,
        description="Only narrative quotes, statement selections, or fact selections needed to resolve ambiguity. Unambiguous numeric answers are assembled automatically.",
    )
    calculation_ids: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("answers", "calculation_ids", mode="before")
    @classmethod
    def empty_selections(cls, value):
        return [] if value is None else value


class PlanRequestInput(StrictToolInput):
    """The planner reads the original question and source scope from graph state."""

    clarification: str | None = Field(
        default=None,
        max_length=500,
        description="Normally omit. Set only to ask about unresolved user intent before retrieval.",
    )


class EvidenceFinalizationInput(StrictToolInput):
    """The production graph selects evidence from its validated state."""

    ready: Literal[True] = Field(
        default=True,
        description="Finalize the validated request plan from stored evidence. Normally omit; no facts, prose, quotes or calculator IDs need to be repeated.",
    )


class CalculatorInput(StrictToolInput):
    # Use fact_id_1/fact_id_2 for unary and binary formulas. The list form lets
    # SUM use the calculator's full supported input range without a wider schema.
    fact_id_1: str | None = Field(default=None, min_length=1, max_length=100)
    fact_id_2: str | None = Field(
        default=None,
        max_length=100,
        description="Second validated fact ID for a binary operation.",
    )
    fact_ids: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=20,
        description="Validated fact IDs for SUM when adding more than two facts.",
    )
    operation: CalculationOperationName
    periods: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Number of years/periods elapsed. Required only when operation is cagr."
        ),
    )
    decimal_places: int | None = Field(
        default=None,
        ge=0,
        le=12,
        description="Optional result rounding requested by the user.",
    )

    @model_validator(mode="after")
    def validate_operation_shape(self) -> CalculatorInput:
        if self.fact_ids is not None:
            if self.fact_id_1 is not None or self.fact_id_2 is not None:
                raise ValueError("Use fact_ids or fact_id_1/fact_id_2, not both.")
            input_fact_ids = tuple(self.fact_ids)
        else:
            if self.fact_id_1 is None:
                raise ValueError("fact_id_1 is required unless fact_ids is provided.")
            input_fact_ids = (self.fact_id_1,) + (
                (self.fact_id_2,) if self.fact_id_2 is not None else ()
            )
        if len(set(input_fact_ids)) != len(input_fact_ids) and self.operation in {
            "absolute_change",
            "percentage_change",
            "percentage_point_change",
            "basis_point_change",
            "difference",
            "ratio",
            "percentage_of",
            "cagr",
            "product",
        }:
            return self
        try:
            CalculationRequest(
                operation=self.operation,
                input_fact_ids=input_fact_ids,
                periods=self.periods,
                decimal_places=self.decimal_places,
            )
        except ValueError as error:
            raise ValueError(str(error)) from error
        return self


class StatementLookupInput(StrictToolInput):
    ticker: str = Field(min_length=1, max_length=10)
    filing_year: str = Field(
        pattern=r"^(?:19|20)\d{2}$",
        description="Fiscal year of the 10-K source; the table may include earlier periods.",
    )
    statement_type: str = Field(
        min_length=2,
        max_length=240,
        description="Exact requested table title or specific subject, including qualifiers: any indexed 10-K table or schedule, not just primary financial statements. Copy the planned metric. Existing primary-statement names remain accepted.",
    )
    unresolved_requirement_ids: list[str] = Field(default_factory=list, max_length=40)

    @field_validator("ticker", mode="before")
    @classmethod
    def normalize_ticker(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("ticker must be a string")
        ticker = value.strip().upper()
        if not TICKER_RE.fullmatch(ticker):
            raise ValueError("ticker must be a valid symbol")
        return ticker

    @field_validator("filing_year", mode="before")
    @classmethod
    def validate_filing_year(cls, value: object) -> str:
        if not isinstance(value, str) or not YEAR_RE.fullmatch(value.strip()):
            raise ValueError(
                "filing_year must be a four-digit year from 1900 through 2099"
            )
        return value.strip()

    @field_validator("statement_type", mode="before")
    @classmethod
    def normalize_statement_type(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("statement_type must be a string")
        normalized = value.strip().casefold().replace("-", "_").replace(" ", "_")
        terms = StructuredDocumentLookup._terms(normalized.replace("_", " "))
        matching = [
            name
            for name in get_args(StatementType)
            if StructuredDocumentLookup._terms(name.replace("_", " "))
            == terms - {"consolidated"}
        ]
        return matching[0] if len(matching) == 1 else value.strip()
