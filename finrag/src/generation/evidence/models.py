"""Strict Pydantic schemas for evidence selection, synthesis, and auditing."""

from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


class EvidenceQuote(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source_id: str
    excerpt: str = Field(min_length=1, max_length=1500)


class NarrativePoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    heading: str = Field(
        default="",
        max_length=90,
        description="Optional short descriptive heading in plain text, with no Markdown or citations.",
    )
    text: str = Field(
        min_length=1,
        max_length=1500,
        description="A complete stored source observation. Preserve company, period, units, bounds and caveats; do not invent a claim from a fragment or heading.",
    )
    quote_indices: list[int] = Field(
        min_length=1,
        max_length=24,
        description="Zero-based indices of responsive quotes that support this point, within this requirement only.",
    )


class RequirementAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    requirement_id: str
    fact_ids: list[str] = Field(default_factory=list, max_length=24)
    quotes: list[EvidenceQuote] = Field(default_factory=list, max_length=24)
    summary: str | None = Field(default=None, max_length=2000)
    draft_points: list[NarrativePoint] = Field(default_factory=list, max_length=24)
    statement_id: str | None = None
    unavailable_reason: str | None = Field(default=None, max_length=300)
    coverage_gap: str | None = Field(default=None, max_length=1000)

    @field_validator("fact_ids", "quotes", mode="before")
    @classmethod
    def empty_selections(cls, value):
        return [] if value is None else value


class RelationshipAssessment(BaseModel):
    source_relationship: str | None = Field(
        default=None,
        max_length=1500,
        description="FIRST select a literal source sentence describing what the evidence actually establishes. Never copy the proposed claim or requested label as a source statement.",
    )
    missing_premise: str | None = Field(
        default=None,
        max_length=300,
        description="Identify any extra premise needed to connect that source relationship to the claim/request. Return null only when no extra assumption is needed. Related financial concepts do not establish each other.",
    )
    supports_requested_relationship: bool | None = Field(
        default=None,
        description="True only if this evidence contributes directly to an explicitly requested relationship. Accept one supported part of a multi-part answer, including an evidenced negative answer; do not demand all parts from each quote/point.",
    )


class QuoteAssessment(RelationshipAssessment):
    model_config = ConfigDict(extra="forbid")
    source_subject: str | None = Field(
        default=None,
        description="Select the full SOURCE label naming the economic subject of THIS observation. Preserve coordinated business names. A product mentioned in a multi-business spending list does not own that aggregate. Use source wording, not the requested label.",
    )
    source_subject_type: (
        Literal[
            "business_area",
            "asset_or_product",
            "company",
            "metric_or_action",
            "unresolved",
        ]
        | None
    ) = Field(
        default=None,
        description="Classify the SOURCE subject independently. Business_area is an economic activity; asset_or_product is an actual asset/product; company is the corporate actor. A quantity, status, forecast or requested observation is metric_or_action, never a business.",
    )
    source_is_aggregate: bool = Field(
        default=False,
        description="True when an amount, trend or judgment applies to a broader entity or multiple businesses without isolating the requested subject. A product mention does not allocate a combined spending trend to it. Listing activities that directly apply to each named product is not itself an aggregate. False for company-wide requests or observations isolated to the requested business.",
    )
    source_observation: str | None = Field(
        default=None,
        description="The exact stored quote being assessed, not a neighboring quotation. Distinguish its historical result, current condition, and future outlook.",
    )
    reason: str = Field(
        max_length=180,
        description="One concise sentence: compare the quote's actual observation with the requested relationship. Shared entities or related topics alone are insufficient.",
    )
    scope_matches: bool = Field(
        default=True,
        description="True only if the source-attributed business/product and observation match the requirement. Company-wide or another business's results cannot answer a segment-specific outlook.",
    )
    answers_question: bool = Field(
        description="True if this specific quote contributes responsive evidence, including a negative answer to a yes/no question. False for unrelated or wrong-business material."
    )


class PointAssessment(RelationshipAssessment):
    model_config = ConfigDict(extra="forbid")
    assertion_evidence: dict[str, list[str]] | None = Field(
        default=None,
        description="Separate literal evidence for every sentence in a multi-sentence point; a whole-point verdict cannot replace missing sentence support.",
    )
    evidence_spans: list[str] = Field(
        description="Select stored evidence snippets from this point's allowed values that together establish EVERY assertion in its heading and text. Read the source and its attribution context first. Return [] when none establish the claim; never repeat the proposed claim as evidence."
    )
    unsupported_details: list[str] = Field(
        max_length=12,
        description="Select ONLY assertions actually made in this point's heading or text that the evidence does not establish. Never list missing strategies, forecasts, numbers or other details the point did not assert. Coverage is assessed separately. Empty if every assertion in THIS point is supported and responsive.",
    )


class DetailCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requested_detail: str = Field(
        min_length=1,
        max_length=240,
        description="One independently requested detail from the ORIGINAL question, for this requirement's company, period and source. Inventory every requested comparison dimension separately; do not add unrequested details.",
    )
    point_indices: list[int] = Field(
        default_factory=list,
        description="Select the smallest jointly sufficient set of supported displayed point_index values establishing the ENTIRE detail. Omit rejected and redundant points: every selected index is essential to this proof. Literal points still need point_indices. Empty when the detail remains unsupported; another dimension cannot fill the gap.",
    )
    quote_indices: list[int] = Field(
        default_factory=list,
        description="Responsive quote indices ONLY when the answer will render literal quotes instead of draft points. Otherwise empty. Do not use hidden or rejected evidence to claim displayed coverage.",
    )


class EvidenceAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requested_subject: str | None = Field(
        default=None,
        description="FIRST resolve the actual asset/business/product from the ORIGINAL question, including an omitted subject inherited from the preceding comparison clause. Backlog, deployment, growth and outlook are observations, not business subjects. Planning wording cannot authorize another business. Null for a company-wide metric.",
    )
    requirement_id: str
    reason: str = Field(
        max_length=400,
        description="Define the relationship in the ORIGINAL question's context before judging evidence. For business-model comparisons, revenue sources need principal revenue-generating activities, and capital requirements need productive investment uses/drivers, not credit covenants. If those remain unknown, identify the gap. Accept collective contributions and supported negative answers without adding requirements.",
    )
    quote_indices: list[int] | None = None
    quote_assessments: dict[str, QuoteAssessment] | None = None
    point_support: dict[str, PointAssessment] | None = Field(
        default=None,
        description="Bind each point's HEADING AND TEXT to literal spans from ONLY its attached evidence. A correct sentence under a different financial-topic heading is unsupported.",
    )
    missing_details: list[str] = Field(
        default_factory=list,
        description="List ONLY explicitly requested observations still absent from retained responsive evidence. Do not list unrelated discarded quotes or unrequested details as gaps. Empty when retained quotes fully answer the requirement.",
    )
    detail_coverage: list[DetailCoverage] | None = Field(
        default=None,
        description="For each independently requested detail, identify its support in the answer that will actually be rendered. Include missing details with empty index lists. All requested dimensions must survive point rejection; a global completeness verdict cannot replace this inventory.",
    )
    supported: bool = Field(
        validation_alias=AliasChoices(
            "retained_evidence_complete", "answers_question", "supported"
        ),
        description="Assess ONLY quotes retained with answers_question=true AND scope_matches=true. Rejected extra quotes do not invalidate a requirement answered by the retained quotes. True if the retained responsive evidence answers this requirement completely. This assesses answerability, not whether the user's premise is true: an evidenced NO is an answered question. Do not demand details beyond what was requested.",
    )


class RequirementNeedAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(
        description="Compare this missing observation with the ORIGINAL question. A source-reported change and its drivers do not implicitly request a separate numeric level. Distinguish an actual user requirement from supporting observations invented by planning."
    )
    required_by_user: bool = Field(
        description="True ONLY if the ORIGINAL user question independently asks for this scalar observation, or it is a requested calculation operand. A source-reported change does not ask for a separate numeric level. A synthetic planning evidence_question cannot make a supporting value user-requested."
    )


class NarrativeAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assessments: list[EvidenceAssessment] = Field(min_length=1, max_length=41)
    unresolved_requirements: dict[str, RequirementNeedAssessment] = Field(
        default_factory=dict,
        description="FIRST decide which missing observations were independently requested by the user. A supporting value invented by planning is not a coverage gap.",
    )
    coverage_reason: str = Field(
        default="",
        max_length=600,
        description="Concisely identify missing original-request clauses, subjects, sources, periods or details. Do not introduce unrequested details.",
    )
    request_complete: bool = Field(
        default=True,
        description="Check the ENTIRE PLAN against the original request, including other_requirements assigned to separate audit batches. False only for a requested clause missing from the entire plan. Evidence completeness belongs in each assessment, never this flag. Preserve inherited business subjects across comparison clauses.",
    )


class EvidenceSynthesis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    interpretation: str = Field(
        min_length=10,
        max_length=1800,
        description="Interpret only the supplied verified observations. Do not calculate, add new numbers or facts, or assert unsupported causation. Put citations in source_ids.",
    )
    source_ids: list[str] = Field(min_length=1, max_length=24)
    observation_ids: list[str] = Field(
        default_factory=list,
        min_length=1,
        description="IDs of the supplied observations actually used in this interpretation. Use only available_observation_ids; these track individual claims even when several share one source.",
    )


class NarrativePassageAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement_id: str
    evidence_scope: str | None = Field(
        default=None,
        description="Before drafting, state this requirement's locked company, document period/type and requested financial relationship. Identify its business/product when applicable and the same subject in the candidate evidence. Do not answer another company's requirement or select another segment's product or outlook; preserve inherited business scope across clauses.",
    )
    passage_ids: list[str] = Field(default_factory=list, max_length=24)
    quotes: list[EvidenceQuote] = Field(default_factory=list, max_length=24)
    draft_points: list[NarrativePoint] = Field(default_factory=list, max_length=24)
    unavailable_reason: str | None = None


class NarrativePassageSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answers: list[NarrativePassageAnswer] = Field(max_length=40)
