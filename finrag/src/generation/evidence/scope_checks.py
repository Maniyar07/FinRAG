"""Pure business-scope, investment-driver, and point-proof verification helpers."""

from __future__ import annotations

import re

from src.financial.metric_terms import normalize_financial_term
from src.generation.evidence.models import PointAssessment
from src.generation.evidence.text_passages import _assertions, evidence_text


def _reported_scopes(text):
    """Keep coordinated reporting labels intact when summarizing their measures."""
    metric = r"(?:revenues?|(?:gross |operating |net )?(?:margin|profit)|costs?|expenses?)"
    label = r"[\w-]+(?:\s+[\w-]+)*?\s+(?:and|&)\s+[\w-]+(?:\s+[\w-]+)*?"
    patterns = (
        rf"(?:^|[.!?;]\s+)(?:Cost of\s+)?(?P<scope>{label})\s+(?P<metric>{metric})\b",
        rf"\b(?P<metric>{metric})\s+(?:for|of)\s+(?P<scope>{label})(?=\s+(?:increased|decreased|grew|fell|was|were|is|are)\b)",
    )
    return [
        (match["scope"], match["metric"])
        for pattern in patterns
        for match in re.finditer(pattern, text, re.I)
    ]


def _business_scopes(text):
    return [
        match[1]
        for match in re.finditer(
            r"\b(?:our|its|their|the)\s+((?:[\w-]+\s+){0,3}[\w-]+\s+(?:and|&)\s+[\w-]+(?:\s+[\w-]+){0,3})\s+(?:business(?:es)?|segments?)\b",
            text,
            re.I,
        )
    ]


def _reporting_scopes(requirement, sources):
    if not requirement.get("subject"):
        return []
    return list(
        dict.fromkeys(
            label
            for source in sources.values()
            if source.get("ticker") == requirement["ticker"]
            and str(source.get("fiscal_year")) == str(requirement["source_year"])
            for label in _business_scopes(
                evidence_text(str(source.get("evidence_text", "")))
            )
        )
    )


def _scope_exclusion(requirement, text, reporting_scopes=()):
    """Reject explicit broader-scope observations before drafting, not afterward."""
    subject = requirement.get("subject")
    if not subject:
        return None
    generic = {"business", "area", "division", "segment", "product"}
    words = [
        word
        for word in re.findall(r"\w+", subject)
        if normalize_financial_term(word) - generic
    ]
    if not words:
        return None
    head = normalize_financial_term(words[-1])
    requested = normalize_financial_term(subject) - generic
    listing = re.search(
        r"\b(?:spend(?:ing)?|investments?|capital expenditures?)\b.*?\b(?:including|such as|like)\b",
        text,
        re.I,
    )
    if (
        listing
        and re.search(r",|\band\b", text[listing.end() :], re.I)
        and not head.intersection(normalize_financial_term(text[: listing.end()]))
    ):
        return "A shared multi-product spending trend does not establish this business-specific outlook."
    front = re.search(
        r"\b(?:on|with respect to)\s+(?:the\s+)?([\w -]+?)\s+front\b", text, re.I
    )
    if front:
        reported = normalize_financial_term(front[1])
        if (
            reported < requested
            and not reported.intersection(head)
            and any(
                requested < normalize_financial_term(label)
                for label in reporting_scopes
            )
        ):
            return (
                "The observation names a broader business rather than the requested business."
            )
    if re.search(
        r"\b(?:impact|compared|growth|margin|profit|spending|increas\w*|decreas\w*|grew|fell)\b|\$|\d+\s*%|\b(?:revenues?|costs?)\s+\(?\d",
        text,
        re.I,
    ):
        for label in [
            *_business_scopes(text),
            *(scope for scope, _ in _reported_scopes(text)),
        ]:
            heads = set().union(
                *(
                    normalize_financial_term(part.split()[-1])
                    for part in re.split(r"\s+(?:and|&)\s+", label, flags=re.I)
                )
            )
            if requested & heads and not heads.issubset(requested):
                return "The judgment applies to a combined business, not an isolated component."
    return None


def _scope_contracted(assertion, evidence):
    terms = normalize_financial_term(assertion)
    individual = []
    for proof in evidence:
        for label, _ in _reported_scopes(proof):
            proof = re.sub(re.escape(label), "", proof, flags=re.I)
        individual.append(proof)
    for span in evidence:
        for scope, metric in _reported_scopes(span):
            scope_terms = normalize_financial_term(scope) - {"and", "of", "our", "the"}
            heads = set().union(
                *(
                    normalize_financial_term(part.split()[-1])
                    for part in re.split(r"\s+(?:and|&)\s+", scope, flags=re.I)
                )
            )
            if (
                normalize_financial_term(metric).issubset(terms)
                and terms & heads
                and not heads.issubset(terms)
            ):
                narrow = " ".join(
                    word
                    for word in scope.split()
                    if normalize_financial_term(word) & (terms & scope_terms)
                )
                if not any(
                    re.search(
                        r"\b" + re.escape(narrow) + r"\s+" + re.escape(metric) + r"\b",
                        proof,
                        re.I,
                    )
                    for proof in individual
                ):
                    return True
    return False


def _investment_requirement(requirement):
    return re.search(
        r"\b(?:capital|investment)\s+(?:requirements?|needs?|expenditures?|spending|uses?|drivers?)\b",
        requirement["metric"],
        re.I,
    )


def _investment_policy_gap(requirement, quote, context):
    # Accounting treatment can describe existing assets without establishing
    # their investment needs. This rule is independent of company and period.
    requested = _investment_requirement(requirement)
    policy = re.search(
        r"\b(?:depreciat\w*|amortiz\w*|useful lives|carrying (?:value|amount))\b",
        context,
        re.I,
    )
    investment = re.search(
        r"\b(?:capital expenditures?|capex|invest\w*|expan\w*|construct\w*|purchas\w*|acquir\w*|requir\w*|need\w*)\b",
        quote,
        re.I,
    )
    if requested and policy and not investment:
        return "Retrieve productive investment uses and capital-expenditure drivers."
    return None


def _investment_sentences(
    requirement, candidates, sentences, passages, reporting_scopes=()
):
    if not _investment_requirement(requirement):
        return []
    return [
        key
        for passage_id in candidates
        for key, sentence in sentences.items()
        if sentence["passage_id"] == passage_id
        and not _scope_exclusion(requirement, sentence["text"], reporting_scopes)
        and re.search(
            r"\b(?:capital expenditures?|capex|investments?)\b",
            sentence["text"],
            re.I,
        )
        and re.search(
            r"\b(?:to support|mainly for|primarily for|to expand)\b",
            sentence["text"],
            re.I,
        )
        and not _investment_policy_gap(
            requirement, sentence["text"], passages[passage_id].get("context", "")
        )
    ]


def _cost_structure_gap(requirement, quotes):
    if (
        not {"cost", "structure"}.issubset(
            normalize_financial_term(requirement["metric"])
        )
        or not quotes
    ):
        return None
    accounting = r"(?:\b(?:depreciation|amortization)\b.*\bincluded\b|\blease expense\b.*\brecognized\b)"
    total = r"^Cost of revenues?\s*(?:\(\d+\))?\s*[$\d]"
    if all(
        re.search(accounting, quote, re.I) or re.search(total, quote, re.I)
        for quote in quotes
    ):
        return "Retrieve operating cost inputs and drivers, including cost-of-revenue components."
    return None


def _point_supported(review, point, quotes):
    if (
        not isinstance(review, PointAssessment)
        or review.unsupported_details
        or not review.evidence_spans
        or review.missing_premise
        or review.supports_requested_relationship is False
    ):
        return False
    attached = [evidence_text(quotes[index]) for index in point["quote_indices"]]
    if review.source_relationship is not None and not any(
        evidence_text(review.source_relationship) in quote for quote in attached
    ):
        return False
    if not all(
        span and any(span in quote for quote in attached)
        for span in map(evidence_text, review.evidence_spans)
    ):
        return False
    if (
        not point["heading"]
        and len(attached) == 1
        and evidence_text(point["text"]) == attached[0]
    ):
        return True
    assertions = _assertions(point["text"])
    if len(assertions) > 1:
        if review.assertion_evidence is None or set(review.assertion_evidence) != {
            str(i) for i in range(len(assertions))
        }:
            return False
        return all(
            spans
            and all(
                span and any(evidence_text(span) in quote for quote in attached)
                for span in spans
            )
            and not _scope_contracted(assertions[int(index)], spans)
            for index, spans in review.assertion_evidence.items()
        )
    return not _scope_contracted(point["text"], review.evidence_spans)


def _point_options(claim, point):
    return list(
        dict.fromkeys(
            span
            for index in point["quote_indices"]
            for span in re.split(r"(?<=[.!?;])\s+", claim["quotes"][index])
            if span.strip()
        )
    )


def _resolve_proof_indices(indices, options):
    if any(type(index) is not int or not 0 <= index < len(options) for index in indices):
        raise ValueError("Audit proof references evidence outside its own point.")
    return [options[index] for index in indices]


def _source_anchor_options(claim, index, requirements):
    subject = normalize_financial_term(claim["requirement"].get("subject") or "")
    observations = (
        set().union(
            *(normalize_financial_term(item["metric"]) for item in requirements)
        )
        - subject
    )
    attribution = (
        claim.get("attribution_texts", [""] * len(claim["quotes"]))[index]
        + " "
        + claim["quotes"][index]
    )
    words = list(
        dict.fromkeys(
            word
            for word in re.findall(r"\b[^\W\d_]+\b", evidence_text(attribution))
            if normalize_financial_term(word)
            and not normalize_financial_term(word).issubset(observations)
            and word.casefold()
            not in {"business", "area", "division", "segment", "product"}
        )
    )
    labels = [scope for scope, _ in _reported_scopes(attribution)]
    return list(
        dict.fromkeys(
            [
                *labels,
                *sorted(
                    words,
                    key=lambda word: not bool(normalize_financial_term(word) & subject),
                ),
            ]
        )
    )
