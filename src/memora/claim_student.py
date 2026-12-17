"""Conservative source-anchored relation student.

This Phase 3B baseline learns exact, entity-anonymized source templates from
teacher-generated train rows. Each structured claim decision is stored as a
separate head. Unknown templates, ambiguous heads, literal objects, unresolved
attributions and unsupported temporal spans abstain rather than being guessed.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from memora.claims import ClaimInput, EvidenceInput, ExtractionPayload
from memora.extractors import ProviderOutput
from memora.student import EntityStudentModel, TeacherExample, load_teacher_supervision_jsonl, predict_entity_mentions
from memora.teacher_dataset import validate_extraction_payload

_ALGORITHM = "source-anchored-structured-cue-relation-v2"
_MODEL_MAX_BYTES = 10 * 1024 * 1024
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_RE = re.compile(r"<[^>]+>|\w+|[^\w\s]", re.UNICODE)
_DATE_RE = re.compile(r"\b\d{4}(?:-\d{2}(?:-\d{2})?)?\b")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+|\r?\n+")
_PRECISIONS = {"year", "month", "day", "instant", "approximate", "unknown"}
_PREDICATE_OBJECT_KINDS = {
    "lives_in": "entity",
    "works_for": "entity",
    "located_in": "entity",
    "member_of": "entity",
    "participated_in": "entity",
    "related_to": "entity",
    "has_attribute": "literal",
}
_FIELD_NAMES = (
    "predicate_id",
    "object_kind",
    "assertion_mode",
    "polarity",
    "hedged",
    "attribution_roles",
    "valid_from",
    "valid_to",
    "time_notes",
)
_MANDATORY_FIELDS = (
    "predicate_id", "object_kind", "assertion_mode", "polarity", "hedged", "attribution_roles"
)
_ASSERTION_MODES = {"stated", "reported", "believed", "hypothetical", "inferred"}
_ATTRIBUTION_ACTS = {"said", "believes", "supposes"}

_CUE_TEMPLATE_PREFIX = "__cue__:"
_CUE_PATTERNS = (
    ("employment", re.compile(r"\bwork(?:s|ed|ing)?\s+(?:for|at)\b", re.IGNORECASE)),
    ("residence", re.compile(r"\bliv(?:e|es|ed|ing)\s+in\b", re.IGNORECASE)),
    ("membership", re.compile(r"\b(?:join(?:s|ed|ing)|member\s+of)\b", re.IGNORECASE)),
    ("participation", re.compile(r"\b(?:participat(?:e|es|ed|ing)\s+in|attend(?:s|ed|ing))\b", re.IGNORECASE)),
    ("location", re.compile(r"\b(?:locat(?:e|es|ed|ing)|held\s+in)\b", re.IGNORECASE)),
    ("relatedness", re.compile(r"\brelat(?:e|es|ed|ing)\s+to\b", re.IGNORECASE)),
)
_CUE_SUBJECT_TYPES: dict[str, set[str] | None] = {
    "employment": {"person"},
    "residence": {"person"},
    "membership": {"person"},
    "participation": {"person"},
    "location": None,
    "relatedness": None,
}
_CUE_OBJECT_TYPES: dict[str, set[str] | None] = {
    "employment": {"organization"},
    "residence": {"place"},
    "membership": {"organization", "group"},
    "participation": {"event", "project"},
    "location": {"place"},
    "relatedness": None,
}
_LITERAL_HEAD_RE = re.compile(
    r"^\s*(?P<negative_aux>(?:(?:has|have|does|do|did|is|are|was|were)\s+(?:not|never)\s+|no\s+longer\s+))?"
    r"(?P<modal>(?:may|might|could|would|will|probably|possibly|likely)\s+)?"
    r"(?P<verb>has|have|own(?:s|ed)?|like(?:s|d)?|visit(?:s|ed)?|move(?:s|d)?|"
    r"train(?:s|ed|ing)?|speak(?:s|ing)?|resign(?:s|ed)?|appoint(?:s|ed)?|"
    r"co-?found(?:s|ed)?|approv(?:e|es|ed)|confirm(?:s|ed)?|expir(?:e|es|ed)|"
    r"arriv(?:e|es|ed|ing)|join(?:s|ed|ing)|be|is|are|was|were)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_SUBJECT_PRONOUN_RE = re.compile(r"\b(?:she|he|they|her|him|their)\b", re.IGNORECASE)
_MONTH_NUMBERS = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}


@dataclass(frozen=True, slots=True)
class _Mention:
    ref: str
    entity_type: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class RelationTemplate:
    key: str
    fields: dict[str, Any]
    ambiguous_heads: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ClaimStudentModel:
    schema_version: int
    algorithm: str
    teacher_id: str
    teacher_version: str
    train_digest_sha256: str
    training_example_ids: tuple[str, ...]
    templates: dict[str, RelationTemplate]


@dataclass(frozen=True, slots=True)
class ClaimStudentTrainingResult:
    model: ClaimStudentModel
    validation_report: dict[str, Any]
    validation_predictions_jsonl: str


@dataclass(frozen=True, slots=True)
class _Candidate:
    key: str
    subject_ref: str
    object_ref: str | None
    sentence_start: int
    sentence_end: int
    sentence: str
    other_refs: tuple[str, ...]


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate_json_object_key")
        value[key] = item
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"nonstandard_json_constant:{value}")


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BREAK_RE.finditer(text):
        end = match.start()
        if text[start:end].strip():
            spans.append((start, end))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _sentence_for_span(
    spans: Sequence[tuple[int, int]],
    start_char: int,
    end_char: int,
) -> tuple[int, int] | None:
    for start, end in spans:
        if start <= start_char and end_char <= end:
            return start, end
    return None


def _mentions_from_entities(entities: Sequence[Mapping[str, Any]], text_length: int) -> list[_Mention]:
    mentions: list[_Mention] = []
    for entity in entities:
        ref = entity.get("ref")
        entity_type = entity.get("entity_type")
        rows = entity.get("mentions", [])
        if not isinstance(ref, str) or not ref or not isinstance(entity_type, str) or not entity_type:
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            start, end = row.get("start_char"), row.get("end_char")
            if (
                isinstance(start, bool) or not isinstance(start, int)
                or isinstance(end, bool) or not isinstance(end, int)
                or start < 0 or end <= start or end > text_length
            ):
                continue
            mentions.append(_Mention(ref, entity_type, start, end))
    mentions.sort(key=lambda item: (item.start, item.end, item.ref))
    return mentions


def _other_entity_refs(
    mentions: Sequence[_Mention],
    subject_ref: str,
    object_ref: str | None,
) -> tuple[str, ...]:
    first_seen: dict[str, int] = {}
    for mention in mentions:
        if mention.ref in {subject_ref, object_ref}:
            continue
        first_seen.setdefault(mention.ref, mention.start)
    return tuple(sorted(first_seen, key=lambda ref: (first_seen[ref], ref)))


def _template_key(
    text: str,
    sentence_start: int,
    sentence_end: int,
    mentions: Sequence[_Mention],
    subject: _Mention,
    object_mention: _Mention | None,
) -> tuple[str, tuple[str, ...]] | None:
    subject_ref = subject.ref
    object_ref = object_mention.ref if object_mention is not None else None
    other_refs = _other_entity_refs(mentions, subject_ref, object_ref)
    other_index = {ref: index for index, ref in enumerate(other_refs)}
    replacements: list[tuple[int, int, str]] = []

    for mention in mentions:
        if mention.start < sentence_start or mention.end > sentence_end:
            continue
        if (mention.start, mention.end, mention.ref) == (subject.start, subject.end, subject.ref):
            marker = f"<SUBJECT:{mention.entity_type}>"
        elif object_mention is not None and (
            mention.start, mention.end, mention.ref
        ) == (object_mention.start, object_mention.end, object_mention.ref):
            marker = f"<OBJECT:{mention.entity_type}>"
        else:
            marker = f"<OTHER:{mention.entity_type}:{other_index[mention.ref]}>"
        replacements.append((mention.start, mention.end, marker))

    if not any(start == subject.start and end == subject.end for start, end, _ in replacements):
        return None
    if object_mention is not None and not any(
        start == object_mention.start and end == object_mention.end
        for start, end, _ in replacements
    ):
        return None

    sentence = text[sentence_start:sentence_end]
    for match in _DATE_RE.finditer(sentence):
        absolute_start = sentence_start + match.start()
        absolute_end = sentence_start + match.end()
        if any(absolute_start < end and start < absolute_end for start, end, _ in replacements):
            continue
        replacements.append((absolute_start, absolute_end, "<DATE>"))

    replacements.sort(key=lambda row: (row[0], row[1]))
    cursor = sentence_start
    pieces: list[str] = []
    for start, end, marker in replacements:
        if start < cursor:
            return None
        pieces.append(text[cursor:start])
        pieces.append(marker)
        cursor = end
    pieces.append(text[cursor:sentence_end])
    normalised = " ".join(
        token if token.startswith("<") and token.endswith(">") else token.casefold()
        for token in _TOKEN_RE.findall("".join(pieces))
    )
    if object_mention is None:
        normalised += " <NO_OBJECT>"
    return normalised, other_refs


def _precision_for_value(value: str) -> str | None:
    if re.fullmatch(r"\d{4}", value):
        return "year"
    if re.fullmatch(r"\d{4}-\d{2}", value):
        return "month"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return "day"
    if "T" in value:
        return "instant"
    return None


def _date_index_for_value(sentence: str, value: str | None) -> int | None:
    if value is None:
        return None
    matches = list(_DATE_RE.finditer(sentence))
    for index, match in enumerate(matches):
        if match.group(0) == value:
            return index
    return None


def _string_leaves(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [item for child in value.values() for item in _string_leaves(child)]
    if isinstance(value, list):
        return [item for child in value for item in _string_leaves(child)]
    return []


def _time_notes_are_source_bound(notes: dict[str, Any] | None, sentence: str) -> bool:
    if notes is None:
        return True
    month_value = notes.get("month") if isinstance(notes, dict) else None
    if isinstance(month_value, str) and re.fullmatch(r"\d{4}-\d{2}", month_value):
        year, month = month_value.split("-")
        month_number = int(month)
        month_names = {number: name for name, number in _MONTH_NUMBERS.items()}
        if month_number in month_names and re.search(
            rf"\b{re.escape(month_names[month_number])}\s+{re.escape(year)}\b",
            sentence,
            re.IGNORECASE,
        ):
            remaining = {key: value for key, value in notes.items() if key != "month"}
            return all(not leaf or leaf in sentence for leaf in _string_leaves(remaining))
    return all(not leaf or leaf in sentence for leaf in _string_leaves(notes))


def _cue_id_between(text: str, subject: _Mention, object_mention: _Mention) -> str | None:
    if subject.end > object_mention.start:
        return None
    between = text[subject.end:object_mention.start]
    hits = [
        (match.end(), cue_id)
        for cue_id, pattern in _CUE_PATTERNS
        for match in pattern.finditer(between)
    ]
    if not hits:
        return None
    # In a coordinated sentence, the cue closest to the object belongs to that pair.
    return max(hits, key=lambda row: row[0])[1]


def _cue_types_compatible(cue_id: str, subject: _Mention, object_mention: _Mention) -> bool:
    subject_types = _CUE_SUBJECT_TYPES.get(cue_id)
    object_types = _CUE_OBJECT_TYPES.get(cue_id)
    if subject_types is not None and subject.entity_type not in subject_types:
        return False
    if object_types is not None and object_mention.entity_type not in object_types:
        return False
    return True


def _claim_clause_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split contrastive propositions while keeping their attribution preambles."""
    local = text[start:end]
    boundaries = list(re.finditer(r",\s*(?:but|while|whereas)\s+", local, re.IGNORECASE))
    result: list[tuple[int, int]] = []
    cursor = 0
    for boundary in boundaries:
        left, right = start + cursor, start + boundary.start()
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if left < right:
            result.append((left, right))
        cursor = boundary.end()
    left, right = start + cursor, end
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    if left < right:
        result.append((left, right))
    return result or [(start, end)]


def _speaker_markers(
    text: str,
    clause_start: int,
    clause_end: int,
    mentions: Sequence[_Mention],
) -> list[tuple[int, str, str]]:
    """Return source-grounded speaker/ref markers in source order."""
    markers: dict[tuple[int, str], str] = {}
    verb_pattern = re.compile(
        r"^\s+(said|says|told|reported|reports|believes|thinks|supposes)\b",
        re.IGNORECASE,
    )
    for mention in mentions:
        if mention.start < clause_start or mention.end > clause_end:
            continue
        match = verb_pattern.match(text[mention.end:clause_end])
        if match is None:
            continue
        verb = match.group(1).casefold()
        act = "believes" if verb in {"believes", "thinks"} else "supposes" if verb == "supposes" else "said"
        markers[(mention.start, mention.ref)] = act

    clause = text[clause_start:clause_end]
    according = re.search(r"\baccording\s+to\s+(?:the\s+)?", clause, re.IGNORECASE)
    if according is not None:
        marker_start = clause_start + according.end()
        comma = text.find(",", marker_start, clause_end)
        search_end = clause_end if comma < 0 else comma
        candidates = [
            mention for mention in mentions
            if marker_start <= mention.start and mention.end <= search_end
        ]
        if candidates:
            chosen = min(candidates, key=lambda item: item.start)
            markers[(chosen.start, chosen.ref)] = "said"
    return [
        (position, ref, act)
        for (position, ref), act in sorted(markers.items())
    ]


def _source_time_notes(clause: str) -> dict[str, Any] | None:
    weekday = re.search(
        r"\bOn\s+(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
        clause,
        re.IGNORECASE,
    )
    if weekday is not None:
        return {"expression": weekday.group(0), "resolved": False}
    month = re.search(
        r"\b(" + "|".join(_MONTH_NUMBERS) + r")\s+(20\d{2})\b",
        clause,
        re.IGNORECASE,
    )
    if month is not None:
        number = _MONTH_NUMBERS[month.group(1).casefold()]
        return {"month": f"{month.group(2)}-{number:02d}"}
    relative = re.search(
        r"\b(?:next\s+year|last\s+(?:spring|summer|autumn|fall|winter)|tomorrow|yesterday)\b",
        clause,
        re.IGNORECASE,
    )
    if relative is not None:
        return {"relative_time": relative.group(0)}
    return None


def _source_validity_fields(clause: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for match in _DATE_RE.finditer(clause):
        value = match.group(0)
        prefix = clause[max(0, match.start() - 24):match.start()].casefold()
        if re.search(r"\b(?:stopped|ceased|ended|left)\b", prefix):
            result["valid_to"] = value
            result["valid_to_precision"] = "year"
        elif re.search(r"\b(?:in|by|since)\s*$", prefix):
            result["valid_from"] = value
            result["valid_from_precision"] = "year"
    return result


def _source_decisions(
    text: str,
    clause_start: int,
    clause_end: int,
    mentions: Sequence[_Mention],
    subject_ref: str,
) -> dict[str, Any]:
    clause = text[clause_start:clause_end]
    speakers = _speaker_markers(text, clause_start, clause_end, mentions)
    conditional = re.search(r"\bif\b", clause, re.IGNORECASE) is not None
    belief = any(act == "believes" for _, _, act in speakers)
    named_reporter = any(ref != subject_ref for _, ref, _ in speakers)
    if conditional:
        mode = "hypothetical"
        attributions = [{"entity_ref": None, "act": "supposes"}]
    elif belief:
        mode = "believed"
        attributions = [{"entity_ref": None, "act": "said"}] + [
            {"entity_ref": ref, "act": act} for _, ref, act in speakers
        ]
    elif named_reporter:
        mode = "reported"
        attributions = [{"entity_ref": None, "act": "said"}] + [
            {"entity_ref": ref, "act": act} for _, ref, act in speakers
        ]
    elif speakers and all(ref == subject_ref for _, ref, _ in speakers):
        mode = "stated"
        attributions = [{"entity_ref": subject_ref, "act": speakers[-1][2]}]
    else:
        mode = "stated"
        attributions = [{"entity_ref": None, "act": "said"}]

    polarity = "negated" if re.search(
        r"\b(?:not|never|no\s+longer|stopped|ceased)\b", clause, re.IGNORECASE
    ) else "affirmed"
    hedged = re.search(r"\b(?:may|might|probably|possibly|likely)\b", clause, re.IGNORECASE) is not None
    return {
        "mode": mode,
        "polarity": polarity,
        "hedged": hedged,
        "attributions": attributions,
        "time_notes": _source_time_notes(clause),
        **_source_validity_fields(clause),
    }


def _literal_value_for_subject(
    text: str,
    clause_start: int,
    clause_end: int,
    subject: _Mention,
) -> tuple[str, str] | None:
    if subject.start < clause_start or subject.end > clause_end:
        return None
    clause = text[clause_start:clause_end]
    if _AMBIGUOUS_SUBJECT_PRONOUN_RE.search(clause):
        return None
    tail = text[subject.end:clause_end]
    match = _LITERAL_HEAD_RE.match(tail)
    if match is None:
        return None
    value_start = match.start("modal") if match.group("modal") else match.start("verb")
    value = tail[value_start:].strip().rstrip(" .!?;,:")
    if not value or len(value) > 4_096:
        return None
    polarity = "negated" if match.group("negative_aux") else "affirmed"
    return value, polarity


def _make_evidence(
    text: str,
    start: int,
    end: int,
    decisions: Mapping[str, Any],
) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "start_char": start,
        "end_char": end,
        "quote": text[start:end],
        "mode": decisions["mode"],
        "hedged": decisions["hedged"],
        "extraction_confidence": 0.5,
        "attributions": decisions["attributions"],
    }
    if decisions.get("time_notes") is not None:
        evidence["time_notes"] = decisions["time_notes"]
    return evidence


def _attribution_roles(
    evidence: EvidenceInput,
    subject_ref: str,
    object_ref: str | None,
    other_refs: Sequence[str],
) -> list[dict[str, str]] | None:
    roles: list[dict[str, str]] = []
    other_index = {ref: index for index, ref in enumerate(other_refs)}
    for item in evidence.attributions:
        if item.entity_ref is None:
            role = "outer"
        elif item.entity_ref == subject_ref:
            role = "subject"
        elif item.entity_ref == object_ref:
            role = "object"
        elif item.entity_ref in other_index:
            role = f"other:{other_index[item.entity_ref]}"
        else:
            return None
        roles.append({"role": role, "act": item.act})
    if evidence.mode == "stated" and len(roles) != 1:
        return None
    if evidence.mode == "reported" and len(roles) < 2:
        return None
    return roles


def _decision_fields(
    claim: ClaimInput,
    evidence: EvidenceInput,
    sentence: str,
    subject_ref: str,
    object_ref: str | None,
    other_refs: Sequence[str],
) -> dict[str, Any] | None:
    roles = _attribution_roles(evidence, subject_ref, object_ref, other_refs)
    if roles is None:
        return None

    valid_from_precision = claim.valid_from_precision or (
        _precision_for_value(claim.valid_from) if claim.valid_from is not None else None
    )
    valid_to_precision = claim.valid_to_precision or (
        _precision_for_value(claim.valid_to) if claim.valid_to is not None else None
    )
    if claim.valid_from is not None and valid_from_precision is None:
        return None
    if claim.valid_to is not None and valid_to_precision is None:
        return None

    from_index = _date_index_for_value(sentence, claim.valid_from)
    to_index = _date_index_for_value(sentence, claim.valid_to)
    if claim.valid_from is not None and from_index is None:
        return None
    if claim.valid_to is not None and to_index is None:
        return None
    if not _time_notes_are_source_bound(evidence.time_notes, sentence):
        return None

    return {
        "predicate_id": claim.predicate_id,
        "object_kind": "entity" if claim.object_entity_ref is not None else "literal",
        "assertion_mode": evidence.mode,
        "polarity": claim.polarity,
        "hedged": evidence.hedged,
        "attribution_roles": roles,
        "valid_from": {
            "present": claim.valid_from is not None,
            "date_index": from_index,
            "precision": valid_from_precision,
        },
        "valid_to": {
            "present": claim.valid_to is not None,
            "date_index": to_index,
            "precision": valid_to_precision,
        },
        "time_notes": evidence.time_notes,
    }




def _cue_training_rows_for_example(example: TeacherExample) -> list[tuple[str, dict[str, Any]]]:
    text = example.input_text
    mentions = _mentions_from_entities(example.target["entities"], len(text))
    sentence_spans = _sentence_spans(text)
    rows: list[tuple[str, dict[str, Any]]] = []
    empty_temporal = {
        "present": False,
        "date_index": None,
        "precision": None,
    }
    for raw_claim in example.target["claims"]:
        claim = ClaimInput.model_validate(raw_claim)
        if claim.object_entity_ref is None:
            if claim.predicate_id == "has_attribute" and claim.object_value is not None:
                fields: dict[str, Any] = {field: None for field in _FIELD_NAMES}
                fields["valid_from"] = dict(empty_temporal)
                fields["valid_to"] = dict(empty_temporal)
                fields["predicate_id"] = "has_attribute"
                fields["object_kind"] = "literal"
                rows.append((_CUE_TEMPLATE_PREFIX + "attribute", fields))
            continue
        for evidence in claim.evidence:
            containing = _sentence_for_span(sentence_spans, evidence.start_char, evidence.end_char)
            if containing is None:
                continue
            start, end = containing
            local = [item for item in mentions if start <= item.start and item.end <= end]
            subjects = [item for item in local if item.ref == claim.subject_ref]
            objects = [item for item in local if item.ref == claim.object_entity_ref]
            for subject in subjects:
                for object_mention in objects:
                    cue_id = _cue_id_between(text, subject, object_mention)
                    if cue_id is None or not _cue_types_compatible(cue_id, subject, object_mention):
                        continue
                    fields = {field: None for field in _FIELD_NAMES}
                    fields["valid_from"] = dict(empty_temporal)
                    fields["valid_to"] = dict(empty_temporal)
                    fields["predicate_id"] = claim.predicate_id
                    fields["object_kind"] = "entity"
                    rows.append((_CUE_TEMPLATE_PREFIX + cue_id, fields))
    return rows

def _training_rows(example: TeacherExample) -> list[tuple[str, dict[str, Any]]]:
    text = example.input_text
    target = example.target
    entity_rows = target["entities"]
    mentions = _mentions_from_entities(entity_rows, len(text))
    sentence_spans = _sentence_spans(text)
    by_ref = {str(entity["ref"]): entity for entity in entity_rows}
    rows: list[tuple[str, dict[str, Any]]] = []

    for raw_claim in target["claims"]:
        claim = ClaimInput.model_validate(raw_claim)
        if claim.predicate_id not in _PREDICATE_OBJECT_KINDS:
            continue
        subject_row = by_ref.get(claim.subject_ref)
        object_row = by_ref.get(claim.object_entity_ref) if claim.object_entity_ref is not None else None
        if subject_row is None or (claim.object_entity_ref is not None and object_row is None):
            continue

        for evidence in claim.evidence:
            containing = _sentence_for_span(sentence_spans, evidence.start_char, evidence.end_char)
            if containing is None:
                continue
            sentence_start, sentence_end = containing
            sentence = text[sentence_start:sentence_end]
            fields = _decision_fields(
                claim,
                evidence,
                sentence,
                claim.subject_ref,
                claim.object_entity_ref,
                _other_entity_refs(
                    [item for item in mentions if sentence_start <= item.start and item.end <= sentence_end],
                    claim.subject_ref,
                    claim.object_entity_ref,
                ),
            )
            if fields is None:
                continue
            in_sentence = [
                item for item in mentions
                if sentence_start <= item.start and item.end <= sentence_end
            ]
            subject_mentions = [item for item in in_sentence if item.ref == claim.subject_ref]
            object_mentions = (
                [item for item in in_sentence if item.ref == claim.object_entity_ref]
                if claim.object_entity_ref is not None else [None]
            )
            if not subject_mentions or not object_mentions:
                continue
            for subject in subject_mentions:
                for object_mention in object_mentions:
                    keyed = _template_key(
                        text, sentence_start, sentence_end, in_sentence, subject, object_mention
                    )
                    if keyed is None:
                        continue
                    key, other_refs = keyed
                    # Recompute attribution roles with the exact entity context encoded by this key.
                    row_fields = _decision_fields(
                        claim, evidence, sentence, claim.subject_ref, claim.object_entity_ref, other_refs
                    )
                    if row_fields is not None:
                        rows.append((key, row_fields))
    return rows


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _merge_template(key: str, rows: Sequence[dict[str, Any]]) -> RelationTemplate:
    fields: dict[str, Any] = {}
    ambiguous: list[str] = []
    for field in _FIELD_NAMES:
        encoded = {_canonical_json(row[field]) for row in rows}
        if len(encoded) == 1:
            fields[field] = rows[0][field]
        else:
            fields[field] = None
            ambiguous.append(field)
    return RelationTemplate(key=key, fields=fields, ambiguous_heads=tuple(ambiguous))


def _make_candidate(
    text: str,
    sentence_start: int,
    sentence_end: int,
    mentions: Sequence[_Mention],
    subject: _Mention,
    object_mention: _Mention | None,
) -> _Candidate | None:
    sentence = text[sentence_start:sentence_end]
    keyed = _template_key(
        text, sentence_start, sentence_end, mentions, subject, object_mention
    )
    if keyed is None:
        return None
    key, other_refs = keyed
    return _Candidate(
        key=key,
        subject_ref=subject.ref,
        object_ref=object_mention.ref if object_mention is not None else None,
        sentence_start=sentence_start,
        sentence_end=sentence_end,
        sentence=sentence,
        other_refs=other_refs,
    )


def _resolve_attributions(
    role_rows: Any,
    subject_ref: str,
    object_ref: str,
    other_refs: Sequence[str],
) -> list[dict[str, Any]] | None:
    if not isinstance(role_rows, list):
        return None
    resolved: list[dict[str, Any]] = []
    for item in role_rows:
        if not isinstance(item, dict) or set(item) != {"role", "act"}:
            return None
        role, act = item["role"], item["act"]
        if role == "outer":
            entity_ref = None
        elif role == "subject":
            entity_ref = subject_ref
        elif role == "object":
            entity_ref = object_ref
        elif isinstance(role, str) and role.startswith("other:"):
            try:
                index = int(role.split(":", 1)[1])
            except ValueError:
                return None
            if index < 0 or index >= len(other_refs):
                return None
            entity_ref = other_refs[index]
        else:
            return None
        if act not in _ATTRIBUTION_ACTS:
            return None
        resolved.append({"entity_ref": entity_ref, "act": act})
    return resolved


def _resolve_temporal_fields(
    fields: Mapping[str, Any],
    sentence: str,
) -> dict[str, Any] | None:
    dates = [match.group(0) for match in _DATE_RE.finditer(sentence)]
    result: dict[str, Any] = {}
    for field_name in ("valid_from", "valid_to"):
        decision = fields.get(field_name)
        if not isinstance(decision, dict) or set(decision) != {"present", "date_index", "precision"}:
            return None
        if not decision["present"]:
            if decision["date_index"] is not None or decision["precision"] is not None:
                return None
            continue
        index = decision["date_index"]
        precision = decision["precision"]
        if (
            isinstance(index, bool) or not isinstance(index, int)
            or index < 0 or index >= len(dates)
            or precision not in _PRECISIONS
        ):
            return None
        result[field_name] = dates[index]
        result[f"{field_name}_precision"] = precision
    return result


def _valid_time_notes(notes: Any, sentence: str) -> bool:
    if notes is None:
        return True
    if not isinstance(notes, dict):
        return False
    return _time_notes_are_source_bound(notes, sentence)


def predict_relation_claims(
    text: str,
    entities: Sequence[Mapping[str, Any]],
    model: ClaimStudentModel,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Predict train-supported cue relations and source-extractive literal claims."""
    if not isinstance(text, str) or not text.strip() or len(text) > 100_000 or "\x00" in text:
        raise ValueError("claim_student_source_text_invalid")
    if len(entities) > 256:
        raise ValueError("claim_student_entity_count_exceeds_schema_limit")
    mentions = _mentions_from_entities(entities, len(text))
    sentence_spans = _sentence_spans(text)
    claims: list[dict[str, Any]] = []
    abstentions = {
        "unseen_template": 0,
        "unseen_cue": 0,
        "ambiguous_template_head": 0,
        "literal_object_decoder_unavailable": 0,
        "literal_claim_abstained": 0,
        "unsupported_predicate_or_object_kind": 0,
        "unresolved_attribution": 0,
        "unresolved_temporal_value": 0,
        "question_sentence": 0,
        "ambiguous_pronoun_sentence": 0,
        "evidence_sentence_too_large": 0,
        "claim_output_limit": 0,
    }
    seen: set[str] = set()
    generalized_pairs: set[tuple[int, str, str]] = set()
    generalized_literal_subjects: set[tuple[int, str]] = set()

    def add_claim(claim: dict[str, Any]) -> bool:
        signature = _canonical_json(claim)
        if signature in seen:
            return False
        if len(claims) >= 256:
            abstentions["claim_output_limit"] += 1
            return False
        seen.add(signature)
        claims.append(claim)
        return True

    # Generalized entity-object relation heads: the cue family is learned from train
    # targets, while argument identity and assertion metadata are bound to this source.
    for sentence_start, sentence_end in sentence_spans:
        sentence = text[sentence_start:sentence_end]
        if len(sentence) > 4_096:
            abstentions["evidence_sentence_too_large"] += 1
            continue
        if "?" in sentence:
            abstentions["question_sentence"] += 1
            continue
        in_sentence = [
            item for item in mentions
            if sentence_start <= item.start and item.end <= sentence_end
        ]
        for subject in in_sentence:
            for object_mention in in_sentence:
                if subject.ref == object_mention.ref:
                    continue
                cue_id = _cue_id_between(text, subject, object_mention)
                if cue_id is None:
                    continue
                cue_template = model.templates.get(_CUE_TEMPLATE_PREFIX + cue_id)
                if cue_template is None:
                    abstentions["unseen_cue"] += 1
                    continue
                if any(field in cue_template.ambiguous_heads for field in ("predicate_id", "object_kind")):
                    abstentions["ambiguous_template_head"] += 1
                    continue
                predicate_id = cue_template.fields.get("predicate_id")
                if (
                    cue_template.fields.get("object_kind") != "entity"
                    or predicate_id not in _PREDICATE_OBJECT_KINDS
                    or _PREDICATE_OBJECT_KINDS.get(str(predicate_id)) != "entity"
                ):
                    abstentions["unsupported_predicate_or_object_kind"] += 1
                    continue
                if not _cue_types_compatible(cue_id, subject, object_mention):
                    abstentions["unsupported_predicate_or_object_kind"] += 1
                    continue
                decisions = _source_decisions(
                    text, sentence_start, sentence_end, in_sentence, subject.ref
                )
                if (
                    decisions["mode"] == "stated" and len(decisions["attributions"]) != 1
                ) or (
                    decisions["mode"] == "reported" and len(decisions["attributions"]) < 2
                ):
                    abstentions["unresolved_attribution"] += 1
                    continue
                if len(decisions["attributions"]) > 4:
                    abstentions["unresolved_attribution"] += 1
                    continue
                time_notes = decisions.get("time_notes")
                if not _valid_time_notes(time_notes, sentence):
                    abstentions["unresolved_temporal_value"] += 1
                    continue
                evidence = _make_evidence(text, sentence_start, sentence_end, decisions)
                claim: dict[str, Any] = {
                    "subject_ref": subject.ref,
                    "predicate_id": predicate_id,
                    "object_entity_ref": object_mention.ref,
                    "polarity": decisions["polarity"],
                    "evidence": [evidence],
                }
                claim.update({
                    key: value for key, value in decisions.items()
                    if key in {"valid_from", "valid_from_precision", "valid_to", "valid_to_precision"}
                })
                if add_claim(claim):
                    generalized_pairs.add((sentence_start, subject.ref, object_mention.ref))

    # Literal has_attribute values are source-extractive. We deliberately do not
    # resolve pronouns or paraphrase an unsupported object from context.
    attribute_template = model.templates.get(_CUE_TEMPLATE_PREFIX + "attribute")
    if (
        attribute_template is not None
        and not any(
            field in attribute_template.ambiguous_heads
            for field in ("predicate_id", "object_kind")
        )
        and attribute_template.fields.get("predicate_id") == "has_attribute"
        and attribute_template.fields.get("object_kind") == "literal"
    ):
        for sentence_start, sentence_end in sentence_spans:
            sentence = text[sentence_start:sentence_end]
            if len(sentence) > 4_096 or "?" in sentence:
                continue
            for clause_start, clause_end in _claim_clause_spans(text, sentence_start, sentence_end):
                clause = text[clause_start:clause_end]
                if _AMBIGUOUS_SUBJECT_PRONOUN_RE.search(clause):
                    abstentions["ambiguous_pronoun_sentence"] += 1
                    continue
                in_clause = [
                    item for item in mentions
                    if clause_start <= item.start and item.end <= clause_end
                ]
                in_sentence = [
                    item for item in mentions
                    if sentence_start <= item.start and item.end <= sentence_end
                ]
                for subject in in_clause:
                    has_entity_relation_cue = any(
                        _cue_id_between(text, subject, object_mention) is not None
                        for object_mention in in_clause
                        if object_mention.ref != subject.ref
                    )
                    if has_entity_relation_cue:
                        continue
                    literal = _literal_value_for_subject(text, clause_start, clause_end, subject)
                    if literal is None:
                        continue
                    object_value, literal_polarity = literal
                    decisions = _source_decisions(
                        text, clause_start, clause_end, in_sentence, subject.ref
                    )
                    decisions["polarity"] = literal_polarity
                    if (
                        decisions["mode"] == "stated" and len(decisions["attributions"]) != 1
                    ) or (
                        decisions["mode"] == "reported" and len(decisions["attributions"]) < 2
                    ):
                        abstentions["unresolved_attribution"] += 1
                        continue
                    if len(decisions["attributions"]) > 4:
                        abstentions["unresolved_attribution"] += 1
                        continue
                    if not _valid_time_notes(decisions.get("time_notes"), clause):
                        abstentions["unresolved_temporal_value"] += 1
                        continue
                    evidence = _make_evidence(text, clause_start, clause_end, decisions)
                    claim = {
                        "subject_ref": subject.ref,
                        "predicate_id": "has_attribute",
                        "object_value": object_value,
                        "polarity": literal_polarity,
                        "evidence": [evidence],
                    }
                    claim.update({
                        key: value for key, value in decisions.items()
                        if key in {"valid_from", "valid_from_precision", "valid_to", "valid_to_precision"}
                    })
                    if add_claim(claim):
                        generalized_literal_subjects.add((sentence_start, subject.ref))

    # Exact normalized sentence templates remain a high-precision fallback for
    # patterns that have explicit training support but no generalized cue rule.
    for sentence_start, sentence_end in sentence_spans:
        sentence = text[sentence_start:sentence_end]
        if len(sentence) > 4_096 or "?" in sentence:
            continue
        in_sentence = [
            item for item in mentions
            if sentence_start <= item.start and item.end <= sentence_end
        ]
        for subject in in_sentence:
            if (sentence_start, subject.ref) not in generalized_literal_subjects:
                literal_candidate = _make_candidate(
                    text, sentence_start, sentence_end, in_sentence, subject, None
                )
                if literal_candidate is not None:
                    literal_template = model.templates.get(literal_candidate.key)
                    if literal_template is None:
                        abstentions["unseen_template"] += 1
                    elif "object_kind" in literal_template.ambiguous_heads:
                        abstentions["ambiguous_template_head"] += 1
                    elif literal_template.fields.get("object_kind") == "literal":
                        abstentions["literal_object_decoder_unavailable"] += 1

            for object_mention in in_sentence:
                if object_mention.ref == subject.ref or (
                    sentence_start, subject.ref, object_mention.ref
                ) in generalized_pairs:
                    continue
                candidate = _make_candidate(
                    text, sentence_start, sentence_end, in_sentence, subject, object_mention
                )
                if candidate is None:
                    continue
                template = model.templates.get(candidate.key)
                if template is None:
                    abstentions["unseen_template"] += 1
                    continue
                ambiguous = set(template.ambiguous_heads)
                if any(field in ambiguous for field in _MANDATORY_FIELDS):
                    abstentions["ambiguous_template_head"] += 1
                    continue
                fields = template.fields
                if fields.get("object_kind") == "literal":
                    abstentions["literal_object_decoder_unavailable"] += 1
                    continue
                predicate_id = fields.get("predicate_id")
                if (
                    fields.get("object_kind") != "entity"
                    or predicate_id not in _PREDICATE_OBJECT_KINDS
                    or _PREDICATE_OBJECT_KINDS.get(str(predicate_id)) != "entity"
                ):
                    abstentions["unsupported_predicate_or_object_kind"] += 1
                    continue

                mode = fields.get("assertion_mode")
                polarity = fields.get("polarity")
                hedged = fields.get("hedged")
                if mode not in _ASSERTION_MODES or polarity not in {"affirmed", "negated"} or not isinstance(hedged, bool):
                    abstentions["ambiguous_template_head"] += 1
                    continue
                attributions = _resolve_attributions(
                    fields.get("attribution_roles"),
                    candidate.subject_ref,
                    candidate.object_ref or "",
                    candidate.other_refs,
                )
                if attributions is None or (mode == "stated" and len(attributions) != 1) or (
                    mode == "reported" and len(attributions) < 2
                ):
                    abstentions["unresolved_attribution"] += 1
                    continue

                temporal_fields = dict(fields)
                source_temporal = _source_validity_fields(sentence)
                for temporal_head in ("valid_from", "valid_to"):
                    if temporal_head in ambiguous:
                        source_value = source_temporal.get(temporal_head)
                        source_precision = source_temporal.get(f"{temporal_head}_precision")
                        source_index = _date_index_for_value(sentence, source_value)
                        temporal_fields[temporal_head] = {
                            "present": source_value is not None and source_index is not None,
                            "date_index": source_index,
                            "precision": source_precision,
                        }
                temporal = _resolve_temporal_fields(temporal_fields, sentence)
                time_notes = None if "time_notes" in ambiguous else fields.get("time_notes")
                if temporal is None or not _valid_time_notes(time_notes, sentence):
                    abstentions["unresolved_temporal_value"] += 1
                    continue

                template_evidence: dict[str, Any] = {
                    "start_char": candidate.sentence_start,
                    "end_char": candidate.sentence_end,
                    "quote": candidate.sentence,
                    "mode": mode,
                    "hedged": hedged,
                    "extraction_confidence": 0.5,
                    "attributions": attributions,
                }
                if time_notes is not None:
                    template_evidence["time_notes"] = time_notes
                template_claim: dict[str, Any] = {
                    "subject_ref": candidate.subject_ref,
                    "predicate_id": predicate_id,
                    "object_entity_ref": candidate.object_ref,
                    "polarity": polarity,
                    "evidence": [template_evidence],
                }
                template_claim.update(temporal)
                add_claim(template_claim)

    payload = ExtractionPayload.model_validate({
        "extractor_name": "memora.student.relation",
        "extractor_version": "relation-cue-v2",
        "entities": [dict(item) for item in entities],
        "claims": claims,
    })
    validate_extraction_payload(text, payload)
    return claims, abstentions



def _claim_signature(
    claim: Mapping[str, Any],
    *,
    include_literal_value: bool = True,
) -> str:
    evidence_rows = claim.get("evidence", [])
    evidence = evidence_rows[0] if isinstance(evidence_rows, list) and evidence_rows else {}
    value = {
        "subject_ref": claim.get("subject_ref"),
        "predicate_id": claim.get("predicate_id"),
        "object_entity_ref": claim.get("object_entity_ref"),
        "object_value": claim.get("object_value") if include_literal_value else None,
        "polarity": claim.get("polarity", "affirmed"),
        "valid_from": claim.get("valid_from"),
        "valid_from_precision": claim.get("valid_from_precision"),
        "valid_to": claim.get("valid_to"),
        "valid_to_precision": claim.get("valid_to_precision"),
        "mode": evidence.get("mode") if isinstance(evidence, Mapping) else None,
        "hedged": evidence.get("hedged") if isinstance(evidence, Mapping) else None,
        "attributions": evidence.get("attributions") if isinstance(evidence, Mapping) else None,
        "time_notes": evidence.get("time_notes") if isinstance(evidence, Mapping) else None,
    }
    return _canonical_json(value)


def evaluate_claim_student(
    model: ClaimStudentModel,
    dataset_content: str,
    *,
    expected_split: str,
) -> tuple[dict[str, Any], str]:
    """Evaluate entity relations and literal claims separately on validation only."""
    if expected_split != "validation":
        raise ValueError("claim_student_evaluation_validation_only_until_design_frozen")
    examples = load_teacher_supervision_jsonl(dataset_content, expected_split="validation")
    entity_tp = entity_fp = entity_fn = 0
    literal_tp = literal_fp = literal_fn = 0
    literal_core_tp = literal_core_fp = literal_core_fn = 0
    literal_value_exact_matches = 0
    predicted_total = gold_literal_total = 0
    predictions: list[str] = []
    source_quote_checks = 0
    abstention_totals: dict[str, int] = defaultdict(int)

    def metrics(tp: int, fp: int, fn: int) -> dict[str, Any]:
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    for example in examples:
        teacher_entities = example.target["entities"]
        predicted, abstentions = predict_relation_claims(example.input_text, teacher_entities, model)
        for key, count in abstentions.items():
            abstention_totals[key] += count
        predicted_total += len(predicted)

        gold_entity = [
            claim for claim in example.target["claims"]
            if claim.get("object_entity_ref") is not None
            and claim.get("predicate_id") in _PREDICATE_OBJECT_KINDS
            and _PREDICATE_OBJECT_KINDS[str(claim.get("predicate_id"))] == "entity"
        ]
        gold_literal = [
            claim for claim in example.target["claims"]
            if claim.get("object_entity_ref") is None
            and claim.get("object_value") is not None
            and claim.get("predicate_id") == "has_attribute"
        ]
        predicted_entity = [claim for claim in predicted if claim.get("object_entity_ref") is not None]
        predicted_literal = [claim for claim in predicted if claim.get("object_entity_ref") is None]

        gold_entity_signatures = {_claim_signature(claim) for claim in gold_entity}
        predicted_entity_signatures = {_claim_signature(claim) for claim in predicted_entity}
        entity_tp += len(gold_entity_signatures & predicted_entity_signatures)
        entity_fp += len(predicted_entity_signatures - gold_entity_signatures)
        entity_fn += len(gold_entity_signatures - predicted_entity_signatures)

        gold_literal_signatures = {_claim_signature(claim) for claim in gold_literal}
        predicted_literal_signatures = {_claim_signature(claim) for claim in predicted_literal}
        literal_tp += len(gold_literal_signatures & predicted_literal_signatures)
        literal_fp += len(predicted_literal_signatures - gold_literal_signatures)
        literal_fn += len(gold_literal_signatures - predicted_literal_signatures)
        gold_literal_total += len(gold_literal)

        gold_literal_core = {
            _claim_signature(claim, include_literal_value=False): claim for claim in gold_literal
        }
        predicted_literal_core = {
            _claim_signature(claim, include_literal_value=False): claim for claim in predicted_literal
        }
        literal_core_tp += len(gold_literal_core.keys() & predicted_literal_core.keys())
        literal_core_fp += len(predicted_literal_core.keys() - gold_literal_core.keys())
        literal_core_fn += len(gold_literal_core.keys() - predicted_literal_core.keys())
        for core in gold_literal_core.keys() & predicted_literal_core.keys():
            if gold_literal_core[core].get("object_value") == predicted_literal_core[core].get("object_value"):
                literal_value_exact_matches += 1

        for claim in predicted:
            evidence = claim["evidence"][0]
            source_quote_checks += int(
                example.input_text[evidence["start_char"]:evidence["end_char"]] == evidence["quote"]
            )
        predictions.append(json.dumps({
            "example_id": example.example_id,
            "extraction": {"entities": teacher_entities, "claims": predicted},
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))

    report = {
        "split": "validation",
        "examples": len(examples),
        "supervision_source": "teacher_generated",
        "entity_input": "teacher_entity_mentions_for_relation_isolation",
        "gold_entity_object_claims": entity_tp + entity_fn,
        "predicted_entity_object_claims": entity_tp + entity_fp,
        "gold_literal_object_claims": gold_literal_total,
        "predicted_literal_object_claims": sum(
            1 for row in predictions
            for claim in json.loads(row)["extraction"]["claims"]
            if claim.get("object_entity_ref") is None
        ),
        "predicted_claims": predicted_total,
        "claim_structure": metrics(entity_tp, entity_fp, entity_fn),
        "literal_claim_structure": metrics(literal_tp, literal_fp, literal_fn),
        "literal_claim_core": metrics(literal_core_tp, literal_core_fp, literal_core_fn),
        "literal_object_value_exact_matches": literal_value_exact_matches,
        "source_quote_exact_match_checks": source_quote_checks,
        "abstentions": dict(sorted(abstention_totals.items())),
        "interpretation": (
            "Teacher agreement only, isolated with teacher-provided entity spans. "
            "Entity-object and literal claims are scored separately. Literal claim-core "
            "agreement does not imply that a paraphrased object value is equivalent; "
            "the separate exact-value count records source-value agreement. GPT-generated "
            "targets are unsigned proposals, not human-verified gold. Pronoun coreference "
            "is not resolved, and literal outputs are copied from source spans."
        ),
    }
    return report, "\n".join(predictions) + "\n"



def add_source_cue_entities(
    text: str,
    entities: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Add bounded source-grounded arguments for explicit relation constructions."""
    if not isinstance(text, str) or not text.strip() or len(text) > 100_000 or "\x00" in text:
        raise ValueError("cue_entity_source_text_invalid")
    if len(entities) > 256:
        raise ValueError("cue_entity_input_exceeds_schema_limit")

    weekday_names = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}
    temporal_openers = {"did", "when", "what", "where", "why", "how", "if", "the", "a", "an"}
    month_names = set(_MONTH_NUMBERS)
    result: list[dict[str, Any]] = []

    for raw_entity in entities:
        entity = dict(raw_entity)
        clean_mentions: list[dict[str, Any]] = []
        for raw_mention in entity.get("mentions", []):
            if not isinstance(raw_mention, Mapping):
                continue
            start, end = raw_mention.get("start_char"), raw_mention.get("end_char")
            if (
                isinstance(start, bool) or not isinstance(start, int)
                or isinstance(end, bool) or not isinstance(end, int)
                or start < 0 or end <= start or end > len(text)
            ):
                continue
            surface = text[start:end]
            folded = surface.casefold()
            sentence = next(
                (text[s:e] for s, e in _sentence_spans(text) if s <= start and end <= e),
                "",
            )
            sentence_start = text.find(sentence) if sentence else -1
            if folded in weekday_names and text[max(0, start - 4):start].casefold().endswith("on "):
                continue
            if folded in month_names and re.match(r"\s+20\d{2}\b", text[end:]):
                continue
            if start == sentence_start and folded in temporal_openers:
                continue
            if folded in {"contract", "notes"} and text[max(0, start - 4):start].casefold().endswith("the "):
                continue

            entity_type = entity.get("entity_type")
            before = text[max(0, start - 32):start].casefold()
            after = text[end:min(len(text), end + 32)].casefold()
            if re.search(r"\b(?:cats?|dogs?|pets?)\s+named\b", before):
                entity_type = "animal"
            elif folded == "chair" and re.match(r"\s+(?:has|said|told|believes)\b", after):
                entity_type = "person"
            elif folded == "plan" and re.match(r"\s*(?:,?\s*)", before) and "approved the " in before:
                entity_type = "project"
            clean_mentions.append(dict(raw_mention))
            entity["entity_type"] = entity_type

        if clean_mentions:
            entity["mentions"] = clean_mentions
            result.append(entity)

    occupied: set[tuple[int, int]] = set()
    for entity in result:
        for mention in entity.get("mentions", []):
            if isinstance(mention, Mapping):
                start, end = mention.get("start_char"), mention.get("end_char")
                if isinstance(start, int) and not isinstance(start, bool) and isinstance(end, int) and not isinstance(end, bool):
                    occupied.add((start, end))

    def add_span(surface: str, start: int, entity_type: str) -> None:
        if not surface or not surface.strip() or len(result) >= 256:
            return
        end = start + len(surface)
        if end > len(text) or (start, end) in occupied or text[start:end] != surface:
            return
        result.append({
            "ref": f"cue-entity-{len(result) + 1:04d}",
            "entity_type": entity_type,
            "name": surface,
            "mentions": [{"start_char": start, "end_char": end, "confidence": 0.5}],
        })
        occupied.add((start, end))

    participation_object = re.compile(
        r"\b(?:attend(?:s|ed|ing)|participat(?:e|es|ed|ing)\s+in)\s+"
        r"(?:the\s+)?(?P<object>(?:20\d{2}\s+)?[A-Za-z][\w'’-]*"
        r"(?:\s+[A-Za-z][\w'’-]*){0,3})",
        re.IGNORECASE,
    )
    location_pair = re.compile(
        r"\b(?P<subject>[A-Za-z][\w'’-]*)\s+is\s+located\s+"
        r"(?:beneath|under|in|at)\s+the\s+"
        r"(?P<object>[A-Za-z][\w'’-]*(?:\s+[A-Za-z][\w'’-]*){0,1})",
        re.IGNORECASE,
    )
    possessive_object = re.compile(
        r"\b[A-Z][A-Za-z'’-]*['’]s\s+(?P<object>passport|car|phone|document|letter|"
        r"house|home|account|ticket|bag|laptop)\b",
        re.IGNORECASE,
    )
    reported_document = re.compile(
        r"\baccording\s+to\s+(?:the\s+)?(?P<source>[A-Za-z][\w'’-]*"
        r"(?:\s+(?:minutes|records|report|memo|email|letter|document))?)",
        re.IGNORECASE,
    )
    action_agent_object = re.compile(
        r"\bthe\s+(?P<agent>[A-Za-z][\w'’-]*)\s+"
        r"(?P<verb>approved|appointed|rejected|adopted|endorsed)\s+"
        r"the\s+(?P<object>[A-Za-z][\w'’-]*)\b",
        re.IGNORECASE,
    )
    human_role = re.compile(
        r"\bthe\s+(?P<role>chair|president|manager|director|teacher|treasurer|"
        r"secretary|captain|founder|owner|supervisor)\s+"
        r"(?=(?:has|have|had|is|was|were|said|says|told|believes)\b)",
        re.IGNORECASE,
    )
    for sentence_start, sentence_end in _sentence_spans(text):
        sentence = text[sentence_start:sentence_end]
        if "?" in sentence:
            continue
        for match in participation_object.finditer(sentence):
            surface = match.group("object")
            add_span(surface, sentence_start + match.start("object"), "event")
        for match in location_pair.finditer(sentence):
            add_span(match.group("subject"), sentence_start + match.start("subject"), "facility")
            add_span(match.group("object"), sentence_start + match.start("object"), "place")
        for match in possessive_object.finditer(sentence):
            surface = match.group("object")
            add_span(surface, sentence_start + match.start("object"), "object")
        for match in reported_document.finditer(sentence):
            surface = match.group("source")
            head = surface.casefold().split()[-1]
            entity_type = "document" if head in {
                "minutes", "records", "report", "memo", "email", "letter", "document"
            } else "person"
            add_span(surface, sentence_start + match.start("source"), entity_type)
        for match in action_agent_object.finditer(sentence):
            add_span(match.group("agent"), sentence_start + match.start("agent"), "organization")
            object_type = "person" if match.group("verb").casefold() == "appointed" else "project"
            add_span(match.group("object"), sentence_start + match.start("object"), object_type)
        for match in human_role.finditer(sentence):
            add_span(match.group("role"), sentence_start + match.start("role"), "person")
    return result



def evaluate_claim_student_end_to_end(
    entity_model: EntityStudentModel,
    claim_model: ClaimStudentModel,
    dataset_content: str,
    *,
    expected_split: str,
) -> tuple[dict[str, Any], str]:
    """Evaluate the actual local provider pipeline on validation only.

    Entity refs are aligned to teacher refs only for scoring, using unique exact
    source spans. The serialized predictions retain the student's own local refs.
    """
    if expected_split != "validation":
        raise ValueError("claim_student_end_to_end_evaluation_validation_only")
    if (
        entity_model.train_digest_sha256 != claim_model.train_digest_sha256
        or set(entity_model.training_example_ids) != set(claim_model.training_example_ids)
    ):
        raise ValueError("end_to_end_student_training_provenance_mismatch")

    examples = load_teacher_supervision_jsonl(dataset_content, expected_split="validation")
    train_ids = set(claim_model.training_example_ids)
    if train_ids & {example.example_id for example in examples}:
        raise ValueError("end_to_end_student_example_leakage_train_validation")

    span_tp = span_fp = span_fn = typed_tp = typed_fp = typed_fn = 0
    entity_tp = entity_fp = entity_fn = 0
    literal_tp = literal_fp = literal_fn = 0
    literal_core_tp = literal_core_fp = literal_core_fn = 0
    literal_value_exact_matches = 0
    source_quote_checks = 0
    predicted_claim_total = 0
    alignment_total = alignment_matched = 0
    abstention_totals: dict[str, int] = defaultdict(int)
    predictions: list[str] = []

    def metrics(tp: int, fp: int, fn: int) -> dict[str, Any]:
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    for example in examples:
        text = example.input_text
        teacher_entities = example.target["entities"]
        predicted_entities = add_source_cue_entities(
            text,
            predict_entity_mentions(text, entity_model),
        )
        predicted_claims, abstentions = predict_relation_claims(text, predicted_entities, claim_model)
        predicted_claim_total += len(predicted_claims)
        for key, count in abstentions.items():
            abstention_totals[key] += count

        gold_spans = {
            (mention["start_char"], mention["end_char"])
            for entity in teacher_entities for mention in entity["mentions"]
        }
        predicted_spans = {
            (mention["start_char"], mention["end_char"])
            for entity in predicted_entities for mention in entity["mentions"]
        }
        gold_typed = {
            (entity["entity_type"], mention["start_char"], mention["end_char"])
            for entity in teacher_entities for mention in entity["mentions"]
        }
        predicted_typed = {
            (entity["entity_type"], mention["start_char"], mention["end_char"])
            for entity in predicted_entities for mention in entity["mentions"]
        }
        span_tp += len(gold_spans & predicted_spans)
        span_fp += len(predicted_spans - gold_spans)
        span_fn += len(gold_spans - predicted_spans)
        typed_tp += len(gold_typed & predicted_typed)
        typed_fp += len(predicted_typed - gold_typed)
        typed_fn += len(gold_typed - predicted_typed)

        gold_refs_by_span: dict[tuple[int, int], list[str]] = defaultdict(list)
        for entity in teacher_entities:
            for mention in entity["mentions"]:
                gold_refs_by_span[(mention["start_char"], mention["end_char"])].append(entity["ref"])

        predicted_ref_map: dict[str, str] = {}
        for entity in predicted_entities:
            span_refs: set[str] = set()
            ambiguous_span = False
            for mention in entity["mentions"]:
                refs = gold_refs_by_span.get((mention["start_char"], mention["end_char"]), [])
                if len(refs) != 1:
                    ambiguous_span = True
                    break
                span_refs.add(refs[0])
            alignment_total += 1
            if not ambiguous_span and len(span_refs) == 1:
                predicted_ref_map[entity["ref"]] = next(iter(span_refs))
                alignment_matched += 1

        aligned_claims: list[dict[str, Any]] = []
        for claim in predicted_claims:
            aligned = dict(claim)
            subject_ref = claim.get("subject_ref")
            if isinstance(subject_ref, str):
                aligned["subject_ref"] = predicted_ref_map.get(subject_ref, f"unmatched:{subject_ref}")
            object_ref = claim.get("object_entity_ref")
            if isinstance(object_ref, str):
                aligned["object_entity_ref"] = predicted_ref_map.get(object_ref, f"unmatched:{object_ref}")
            evidence_rows = claim.get("evidence", [])
            aligned_evidence: list[dict[str, Any]] = []
            if isinstance(evidence_rows, list):
                for evidence in evidence_rows:
                    if not isinstance(evidence, Mapping):
                        continue
                    aligned_item = dict(evidence)
                    attributions = evidence.get("attributions", [])
                    if isinstance(attributions, list):
                        aligned_attributions: list[dict[str, Any]] = []
                        for attribution in attributions:
                            if not isinstance(attribution, Mapping):
                                continue
                            aligned_attribution = dict(attribution)
                            ref = attribution.get("entity_ref")
                            if isinstance(ref, str):
                                aligned_attribution["entity_ref"] = predicted_ref_map.get(
                                    ref, f"unmatched:{ref}"
                                )
                            aligned_attributions.append(aligned_attribution)
                        aligned_item["attributions"] = aligned_attributions
                    aligned_evidence.append(aligned_item)
            aligned["evidence"] = aligned_evidence
            aligned_claims.append(aligned)

        gold_entity = [
            claim for claim in example.target["claims"]
            if claim.get("object_entity_ref") is not None
            and claim.get("predicate_id") in _PREDICATE_OBJECT_KINDS
            and _PREDICATE_OBJECT_KINDS[str(claim.get("predicate_id"))] == "entity"
        ]
        gold_literal = [
            claim for claim in example.target["claims"]
            if claim.get("object_entity_ref") is None
            and claim.get("object_value") is not None
            and claim.get("predicate_id") == "has_attribute"
        ]
        aligned_entity = [claim for claim in aligned_claims if claim.get("object_entity_ref") is not None]
        aligned_literal = [claim for claim in aligned_claims if claim.get("object_entity_ref") is None]

        gold_entity_signatures = {_claim_signature(claim) for claim in gold_entity}
        predicted_entity_signatures = {_claim_signature(claim) for claim in aligned_entity}
        entity_tp += len(gold_entity_signatures & predicted_entity_signatures)
        entity_fp += len(predicted_entity_signatures - gold_entity_signatures)
        entity_fn += len(gold_entity_signatures - predicted_entity_signatures)

        gold_literal_signatures = {_claim_signature(claim) for claim in gold_literal}
        predicted_literal_signatures = {_claim_signature(claim) for claim in aligned_literal}
        literal_tp += len(gold_literal_signatures & predicted_literal_signatures)
        literal_fp += len(predicted_literal_signatures - gold_literal_signatures)
        literal_fn += len(gold_literal_signatures - predicted_literal_signatures)

        gold_literal_core = {
            _claim_signature(claim, include_literal_value=False): claim for claim in gold_literal
        }
        predicted_literal_core = {
            _claim_signature(claim, include_literal_value=False): claim for claim in aligned_literal
        }
        literal_core_tp += len(gold_literal_core.keys() & predicted_literal_core.keys())
        literal_core_fp += len(predicted_literal_core.keys() - gold_literal_core.keys())
        literal_core_fn += len(gold_literal_core.keys() - predicted_literal_core.keys())
        for core in gold_literal_core.keys() & predicted_literal_core.keys():
            if gold_literal_core[core].get("object_value") == predicted_literal_core[core].get("object_value"):
                literal_value_exact_matches += 1

        for claim in predicted_claims:
            evidence = claim["evidence"][0]
            source_quote_checks += int(
                text[evidence["start_char"]:evidence["end_char"]] == evidence["quote"]
            )
        predictions.append(json.dumps({
            "example_id": example.example_id,
            "extraction": {"entities": predicted_entities, "claims": predicted_claims},
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))

    report = {
        "split": "validation",
        "examples": len(examples),
        "supervision_source": "teacher_generated",
        "training_examples": len(claim_model.training_example_ids),
        "training_digest_sha256": claim_model.train_digest_sha256,
        "entity_input": "local_entity_student_predictions",
        "entity_mentions_by_span": metrics(span_tp, span_fp, span_fn),
        "entity_mentions_by_type_and_span": metrics(typed_tp, typed_fp, typed_fn),
        "entity_reference_alignment": {
            "method": "unique_exact_source_span",
            "predicted_entities": alignment_total,
            "uniquely_aligned_entities": alignment_matched,
            "unaligned_entities": alignment_total - alignment_matched,
        },
        "gold_entity_object_claims": entity_tp + entity_fn,
        "predicted_entity_object_claims": entity_tp + entity_fp,
        "entity_object_claim_structure": metrics(entity_tp, entity_fp, entity_fn),
        "gold_literal_object_claims": literal_tp + literal_fn,
        "predicted_literal_object_claims": literal_tp + literal_fp,
        "literal_claim_structure": metrics(literal_tp, literal_fp, literal_fn),
        "literal_claim_core": metrics(literal_core_tp, literal_core_fp, literal_core_fn),
        "literal_object_value_exact_matches": literal_value_exact_matches,
        "predicted_claims": predicted_claim_total,
        "source_quote_exact_match_checks": source_quote_checks,
        "abstentions": dict(sorted(abstention_totals.items())),
        "interpretation": (
            "End-to-end local student agreement on the teacher-generated validation split. "
            "Entities are predicted by the Phase 3A student; Phase 3B relation/literal claims "
            "are predicted only from those entity spans. Teacher entity refs are used only "
            "for scoring, and only when a predicted entity mention has a unique exact-span "
            "match. Unaligned predicted refs count as claim errors, not as gold matches. "
            "All scores are GPT-teacher agreement, not human-gold accuracy."
        ),
    }
    return report, "\n".join(predictions) + "\n"


def train_claim_student(
    train_content: str,
    validation_content: str,
) -> ClaimStudentTrainingResult:
    """Train templates on train only; validation is evaluation-only and test is not read."""
    train = load_teacher_supervision_jsonl(train_content, expected_split="train")
    validation = load_teacher_supervision_jsonl(validation_content, expected_split="validation")
    train_ids = {item.example_id for item in train}
    validation_ids = {item.example_id for item in validation}
    train_groups = {item.group_id for item in train}
    validation_groups = {item.group_id for item in validation}
    if train_ids & validation_ids:
        raise ValueError("claim_student_example_leakage_across_train_validation")
    if train_groups & validation_groups:
        raise ValueError("claim_student_group_leakage_across_train_validation")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in train:
        for key, fields in _training_rows(example):
            grouped[key].append(fields)
        for key, fields in _cue_training_rows_for_example(example):
            grouped[key].append(fields)
    if not grouped:
        raise ValueError("claim_student_has_no_source_anchored_training_templates")
    templates = {
        key: _merge_template(key, rows)
        for key, rows in sorted(grouped.items())
    }
    model = ClaimStudentModel(
        schema_version=1,
        algorithm=_ALGORITHM,
        teacher_id="gpt-6",
        teacher_version="gpt-6-prompt-v1",
        train_digest_sha256=hashlib.sha256(train_content.encode("utf-8")).hexdigest(),
        training_example_ids=tuple(item.example_id for item in train),
        templates=templates,
    )
    report, predictions = evaluate_claim_student(model, validation_content, expected_split="validation")
    report["training_examples"] = len(train)
    report["training_templates"] = len(templates)
    report["training_claim_templates"] = sum(len(_training_rows(item)) for item in train)
    return ClaimStudentTrainingResult(model, report, predictions)


def claim_student_model_to_json(model: ClaimStudentModel) -> str:
    payload = {
        "schema_version": model.schema_version,
        "algorithm": model.algorithm,
        "teacher_id": model.teacher_id,
        "teacher_version": model.teacher_version,
        "train_digest_sha256": model.train_digest_sha256,
        "training_example_ids": list(model.training_example_ids),
        "templates": {
            key: {"fields": row.fields, "ambiguous_heads": list(row.ambiguous_heads)}
            for key, row in sorted(model.templates.items())
        },
    }
    try:
        content = _canonical_json(payload) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValueError("claim_student_model_not_serializable") from exc
    if len(content.encode("utf-8")) > _MODEL_MAX_BYTES:
        raise ValueError("claim_student_model_exceeds_10_mib")
    return content


def claim_student_model_from_json(content: str) -> ClaimStudentModel:
    if not isinstance(content, str):
        raise ValueError("claim_student_model_must_be_text")
    try:
        encoded = content.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("claim_student_model_must_be_utf8") from exc
    if len(encoded) > _MODEL_MAX_BYTES:
        raise ValueError("claim_student_model_exceeds_10_mib")
    try:
        payload = json.loads(
            content,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError("claim_student_model_invalid_json") from exc
    required = {
        "schema_version", "algorithm", "teacher_id", "teacher_version",
        "train_digest_sha256", "training_example_ids", "templates",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("claim_student_model_invalid_shape")
    if payload["schema_version"] != 1 or isinstance(payload["schema_version"], bool) or payload["algorithm"] != _ALGORITHM:
        raise ValueError("claim_student_model_unsupported_version")
    if payload["teacher_id"] != "gpt-6" or payload["teacher_version"] != "gpt-6-prompt-v1":
        raise ValueError("claim_student_model_untrusted_teacher")
    if not isinstance(payload["train_digest_sha256"], str) or not _SHA256_RE.fullmatch(payload["train_digest_sha256"]):
        raise ValueError("claim_student_model_training_digest_invalid")
    ids = payload["training_example_ids"]
    if (
        not isinstance(ids, list) or not ids
        or any(not isinstance(item, str) or not item for item in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("claim_student_model_training_examples_invalid")
    raw_templates = payload["templates"]
    if not isinstance(raw_templates, dict) or not raw_templates or len(raw_templates) > 10_000:
        raise ValueError("claim_student_model_templates_invalid")

    templates: dict[str, RelationTemplate] = {}
    for key, raw in raw_templates.items():
        if not isinstance(key, str) or not key or len(key) > 20_000:
            raise ValueError("claim_student_model_template_key_invalid")
        if not isinstance(raw, dict) or set(raw) != {"fields", "ambiguous_heads"}:
            raise ValueError("claim_student_model_template_invalid")
        fields = raw["fields"]
        ambiguous = raw["ambiguous_heads"]
        if not isinstance(fields, dict) or set(fields) != set(_FIELD_NAMES):
            raise ValueError("claim_student_model_template_fields_invalid")
        if not isinstance(ambiguous, list) or any(item not in _FIELD_NAMES for item in ambiguous):
            raise ValueError("claim_student_model_ambiguous_heads_invalid")
        if len(ambiguous) != len(set(ambiguous)):
            raise ValueError("claim_student_model_ambiguous_heads_invalid")
        if fields["object_kind"] not in {"entity", "literal", None}:
            raise ValueError("claim_student_model_object_kind_invalid")
        if fields["predicate_id"] is not None and (
            not isinstance(fields["predicate_id"], str)
            or fields["predicate_id"] not in _PREDICATE_OBJECT_KINDS
        ):
            raise ValueError("claim_student_model_predicate_invalid")
        if fields["assertion_mode"] is not None and fields["assertion_mode"] not in _ASSERTION_MODES:
            raise ValueError("claim_student_model_assertion_mode_invalid")
        if fields["polarity"] is not None and fields["polarity"] not in {"affirmed", "negated"}:
            raise ValueError("claim_student_model_polarity_invalid")
        if fields["hedged"] is not None and not isinstance(fields["hedged"], bool):
            raise ValueError("claim_student_model_hedged_invalid")
        roles = fields["attribution_roles"]
        if roles is not None:
            if not isinstance(roles, list):
                raise ValueError("claim_student_model_attribution_roles_invalid")
            for role in roles:
                if (
                    not isinstance(role, dict) or set(role) != {"role", "act"}
                    or not isinstance(role["role"], str)
                    or not (
                        role["role"] in {"outer", "subject", "object"}
                        or re.fullmatch(r"other:\d+", role["role"])
                    )
                    or role["act"] not in _ATTRIBUTION_ACTS
                ):
                    raise ValueError("claim_student_model_attribution_roles_invalid")
        for field_name in ("valid_from", "valid_to"):
            decision = fields[field_name]
            if (
                not isinstance(decision, dict)
                or set(decision) != {"present", "date_index", "precision"}
                or not isinstance(decision["present"], bool)
            ):
                raise ValueError("claim_student_model_temporal_head_invalid")
            if decision["present"]:
                if (
                    isinstance(decision["date_index"], bool)
                    or not isinstance(decision["date_index"], int)
                    or decision["date_index"] < 0
                    or decision["precision"] not in _PRECISIONS
                ):
                    raise ValueError("claim_student_model_temporal_head_invalid")
            elif decision["date_index"] is not None or decision["precision"] is not None:
                raise ValueError("claim_student_model_temporal_head_invalid")
        if fields["time_notes"] is not None and not isinstance(fields["time_notes"], dict):
            raise ValueError("claim_student_model_time_notes_invalid")
        try:
            _canonical_json(fields)
        except (TypeError, ValueError) as exc:
            raise ValueError("claim_student_model_template_not_json") from exc
        templates[key] = RelationTemplate(key, fields, tuple(ambiguous))

    return ClaimStudentModel(
        schema_version=1,
        algorithm=_ALGORITHM,
        teacher_id="gpt-6",
        teacher_version="gpt-6-prompt-v1",
        train_digest_sha256=payload["train_digest_sha256"],
        training_example_ids=tuple(ids),
        templates=templates,
    )


class LocalRelationStudentProvider:
    """Opt-in entity-plus-relation provider; relation predictions abstain by default."""

    @property
    def provider_id(self) -> str:
        return "local-relation-student"

    def __init__(self, entity_model: EntityStudentModel, claim_model: ClaimStudentModel) -> None:
        self._entity_model = entity_model
        self._claim_model = claim_model

    def extract(self, text: str) -> ProviderOutput:
        entities = add_source_cue_entities(text, predict_entity_mentions(text, self._entity_model))
        claims, _ = predict_relation_claims(text, entities, self._claim_model)
        return ProviderOutput(
            extractor_name="memora.student.relation",
            extractor_version="relation-cue-v2",
            structured_output={"entities": entities, "claims": claims},
        )
