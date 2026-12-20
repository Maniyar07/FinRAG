"""Pure text normalization, passage chunking, and formatting helpers."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from html import unescape
from textwrap import wrap

from bs4 import BeautifulSoup

AUDIT_POLICY_VERSION = "v1"


def _safe_decimals(pattern: str, text: str) -> set[Decimal]:
    values: set[Decimal] = set()
    for match in re.findall(pattern, text):
        cleaned = match.rstrip(".,").replace(",", "")
        try:
            values.add(Decimal(cleaned))
        except InvalidOperation:
            continue
    return values


def _assertions(text):
    return list(dict.fromkeys(filter(None, re.split(r"(?<=[.!?;])\s+", text.strip()))))


def _evidence_requirement(requirement, requested_objects=()):
    # Search wording can expand terminology, never the user's answer contract.
    output = next(
        (
            item
            for item in requested_objects
            if item["object_id"] == requirement.get("object_id")
        ),
        None,
    )
    return {
        **{
            key: value
            for key, value in requirement.items()
            if key not in {"evidence_question", "retrieval_query"}
        },
        **({"requested_output": output["quote"]} if output else {}),
    }


def _selection_feedback(values, requirement_ids):
    feedback = []
    for value in values:
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                feedback.append(value)
                continue
        if isinstance(value, dict) and isinstance(value.get("assessments"), list):
            for assessment in value["assessments"]:
                if assessment["requirement_id"] in requirement_ids:
                    feedback.append(
                        {
                            key: assessment.get(key)
                            for key in (
                                "requirement_id",
                                "requested_subject",
                                "reason",
                                "missing_details",
                            )
                        }
                    )
        else:
            feedback.append(value)
    return feedback


def _audit_context(context):
    # The original paragraph is supplied once; repeating its growing prefix for
    # every quote can exhaust the audit budget before verification starts.
    return re.sub(
        r"(Original paragraph: \S+\.) Attribution prefix before this quote: .*? \[SELECTED QUOTE\]\.",
        r"\1 Attribution: read this paragraph before the selected quote.",
        context,
        flags=re.S,
    )


def _compact_schema(schema):
    definitions = schema.pop("$defs", {})
    pending, referenced = [schema], set()
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            reference = value.get("$ref", "").removeprefix("#/$defs/")
            if reference in definitions and reference not in referenced:
                referenced.add(reference)
                pending.append(definitions[reference])
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    if referenced:
        schema["$defs"] = {
            key: value for key, value in definitions.items() if key in referenced
        }
    return schema


def evidence_text(value: str) -> str:
    text = (
        BeautifulSoup(value, "html.parser").get_text(" ", strip=True)
        if re.search(r"</?[a-z][^>]*>", value, re.I)
        else unescape(value)
    )
    text = re.sub(r"\[PAGE:\s*\d+\]", " ", text)
    return " ".join(text.split())


def _passage_chunks(text, width=1400):
    chunk = ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        for part in wrap(
            sentence, width=width, break_long_words=False, break_on_hyphens=False
        ):
            if chunk and len(chunk) + len(part) + 1 > width:
                yield chunk
                chunk = ""
            chunk = " ".join(filter(None, (chunk, part)))
    if chunk:
        yield chunk


def evidence_passages(sources: list[Mapping]) -> dict[str, dict]:
    """Give selectable passages stable IDs; selected text always comes from storage."""
    passages = {}
    for source in sources:
        source_passages = []
        body = str(source["evidence_text"])
        body = re.sub(
            r"(?<![.!?])\n\s*\n\[PAGE:\s*\d+\]\s*\n\s*\n(?=[a-z])", " ", body
        )
        stored_text = evidence_text(body)
        table_headers = {}
        complete_tables = []
        for table in reversed(
            list(re.finditer(r"<table\b.*?</table>", body, re.I | re.S))
        ):
            rows = BeautifulSoup(table.group(), "html.parser").find_all("tr")
            columns = "; ".join(
                dict.fromkeys(
                    evidence_text(str(row)) for row in rows if row.find("th")
                )
            )
            excerpt = evidence_text(table.group())
            if len(excerpt) <= 1500 and excerpt in stored_text:
                complete_tables.append((excerpt, columns))
            table_headers.update(
                (evidence_text(str(row)), columns) for row in rows if row.find("td")
            )
            body = (
                body[: table.start()]
                + "\n\n"
                + "\n\n".join(evidence_text(str(row)) for row in rows)
                + "\n\n"
                + body[table.end() :]
            )
        # Keep the source's paragraph as the evidence unit: growth figures,
        # business attribution and outlook caveats must remain together.
        paragraphs = [
            (index, evidence_text(paragraph))
            for index, paragraph in enumerate(re.split(r"\n\s*\n", body))
            if paragraph.strip()
        ]
        for paragraph_index, sentence in paragraphs:
            if (
                not re.search(r"\w", sentence)
                or re.match(r"^(?:#{1,6}\s|\[PAGE:)", sentence)
                or (
                    re.fullmatch(r"(\*\*|__).+\1", sentence)
                    and not re.search(r"[.?!;:]", sentence)
                )
            ):
                continue
            for excerpt in _passage_chunks(sentence):
                if excerpt in stored_text:
                    source_passages.append(
                        {
                            "source_id": source["id"],
                            "excerpt": excerpt,
                            "table_columns": table_headers.get(excerpt),
                            "paragraph_id": f"{source['id']}:{paragraph_index}",
                        }
                    )
        for index, (excerpt, columns) in enumerate(complete_tables):
            source_passages.append(
                {
                    "source_id": source["id"],
                    "excerpt": excerpt,
                    "table_columns": columns,
                    "paragraph_id": f"{source['id']}:table{index}",
                    "complete_table": True,
                }
            )
        for passage in source_passages:
            position = stored_text.index(passage["excerpt"])
            passage["context"] = stored_text[max(0, position - 400) : position]
            passages[f"P{len(passages) + 1}"] = passage
    return passages


def presentation_text(value: str) -> str:
    """Keep source wording while removing styling wrappers and escaping Markdown."""
    text = re.sub(r"(?m)^\s*#{1,6}\s+", "", evidence_text(value))
    text = re.sub(r"(?<!\w)[*_]{1,3}|[*_]{1,3}(?!\w)", "", text)
    return re.sub(r"([\\`*_{}\[\]<>|#])", r"\\\1", text)


def display_value(
    value: object, unit: str, scale: object = None, currency: str | None = None
) -> str:
    amount = format(Decimal(str(value)), ",f")
    displayed_scale = str(scale).removesuffix("s") if scale is not None else None
    parts = (
        amount,
        displayed_scale,
        currency,
        unit.replace("_", " ")
        if unit != currency and (unit != "currency" or currency is None)
        else None,
    )
    return " ".join(str(item) for item in parts if item is not None and str(item) != "")
