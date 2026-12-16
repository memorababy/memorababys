from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memora.teacher_dataset import (
    export_accepted_teacher_data_jsonl,
    reviewer_id_for_token,
    reviewer_tokens_from_env,
    sign_teacher_dataset_record,
    sign_teacher_dataset_record_github_comment,
    validate_reviewer_tokens,
    validate_teacher_dataset_jsonl,
)


def _record(
    text: str,
    *,
    example_id: str = "example-1",
    group_id: str = "group-1",
    split: str = "train",
    status: str = "proposed",
) -> dict:
    mention_start = text.index("Ada")
    quote = "I like pears"
    quote_start = text.index(quote)
    record = {
        "schema_version": 1,
        "example_id": example_id,
        "group_id": group_id,
        "split": split,
        "synthetic": True,
        "source_text": text,
        "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "teacher_id": "gpt-6",
        "teacher_version": "proposal-v1",
        "annotation_status": status,
        "review": None,
        "extraction": {
            "extractor_name": "gpt-6.teacher",
            "extractor_version": "proposal-v1",
            "entities": [{
                "ref": "ada",
                "entity_type": "person",
                "name": "Ada",
                "mentions": [{
                    "start_char": mention_start,
                    "end_char": mention_start + len("Ada"),
                    "confidence": 1.0,
                }],
            }],
            "claims": [{
                "subject_ref": "ada",
                "predicate_id": "has_attribute",
                "object_value": "likes pears",
                "evidence": [{
                    "start_char": quote_start,
                    "end_char": quote_start + len(quote),
                    "quote": quote,
                    "mode": "stated",
                    "extraction_confidence": 0.9,
                    "attributions": [{"entity_ref": "ada", "act": "said"}],
                }],
            }],
        },
    }
    return record


def _jsonl(*records: dict) -> str:
    return "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"


def test_teacher_dataset_validates_unicode_offsets_and_keeps_proposals_out_of_training():
    record = _record('🧠 Ada said, "I like pears."')
    report = validate_teacher_dataset_jsonl(_jsonl(record))

    assert report.records == 1
    assert report.proposed == 1
    assert report.train == 1
    assert report.training_eligible == 0
    assert report.evaluation_eligible == 0


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
def test_jsonl_unicode_line_separators_remain_inside_source_text(separator):
    token = "review-secret-" + "r" * 40
    text = f'Ada said, "I like pears."{separator}A second sentence.'
    proposal = _record(text)
    accepted = sign_teacher_dataset_record(
        proposal,
        reviewer_id="human-reviewer-1",
        reviewer_token=token,
        decision="accepted",
    )
    content = _jsonl(accepted)

    report = validate_teacher_dataset_jsonl(content, {"human-reviewer-1": token})
    exported = export_accepted_teacher_data_jsonl(
        content, split="train", reviewer_tokens={"human-reviewer-1": token}
    )

    assert report.accepted == 1
    assert json.loads(exported)["input_text"] == text


def test_jsonl_crlf_record_delimiters_are_supported():
    record = _record('Ada said, "I like pears."')
    content = _jsonl(record).replace("\n", "\r\n")
    report = validate_teacher_dataset_jsonl(content)
    assert report.records == 1


def test_only_cryptographically_signed_human_accepted_train_records_are_training_eligible():
    token = "review-secret-" + "r" * 40
    proposal = _record('🧠 Ada said, "I like pears."')
    accepted = sign_teacher_dataset_record(
        proposal,
        reviewer_id="human-reviewer-1",
        reviewer_token=token,
        decision="accepted",
    )
    report = validate_teacher_dataset_jsonl(
        _jsonl(accepted),
        {"human-reviewer-1": token},
    )
    assert report.accepted == 1
    assert report.training_eligible == 1


def test_accepted_annotation_requires_review_metadata():
    record = _record('🧠 Ada said, "I like pears."')
    record["annotation_status"] = "accepted"
    with pytest.raises(ValueError, match="invalid_record"):
        validate_teacher_dataset_jsonl(_jsonl(record))


def test_non_synthetic_record_is_rejected():
    record = _record('🧠 Ada said, "I like pears."')
    record["synthetic"] = False
    with pytest.raises(ValueError, match="invalid_record"):
        validate_teacher_dataset_jsonl(_jsonl(record))


def test_teacher_source_text_rejects_blank_and_nul_values():
    blank = _record('Ada said, "I like pears."')
    blank["source_text"] = "   "
    blank["source_sha256"] = hashlib.sha256(blank["source_text"].encode("utf-8")).hexdigest()
    with pytest.raises(ValueError, match="line_1_invalid_record") as blank_error:
        validate_teacher_dataset_jsonl(_jsonl(blank))
    assert "source_text_must_not_be_blank" in str(blank_error.value.__cause__)

    nul = _record('Ada said, "I like pears."')
    nul["source_text"] += "\x00"
    nul["source_sha256"] = hashlib.sha256(nul["source_text"].encode("utf-8")).hexdigest()
    with pytest.raises(ValueError, match="line_1_invalid_record") as nul_error:
        validate_teacher_dataset_jsonl(_jsonl(nul))
    assert "source_text_must_not_contain_nul" in str(nul_error.value.__cause__)


def test_source_hash_must_match_exact_source_text():
    record = _record('🧠 Ada said, "I like pears."')
    record["source_text"] += " Extra."
    with pytest.raises(ValueError, match="invalid_record"):
        validate_teacher_dataset_jsonl(_jsonl(record))


def test_evidence_quote_must_match_source_span():
    record = _record('🧠 Ada said, "I like pears."')
    record["extraction"]["claims"][0]["evidence"][0]["quote"] = "I dislike pears"
    with pytest.raises(ValueError, match="invalid_record"):
        validate_teacher_dataset_jsonl(_jsonl(record))


def test_attribution_references_must_resolve_to_dataset_entities():
    record = _record('🧠 Ada said, "I like pears."')
    record["extraction"]["claims"][0]["evidence"][0]["attributions"][0]["entity_ref"] = "missing"
    with pytest.raises(ValueError, match="invalid_record"):
        validate_teacher_dataset_jsonl(_jsonl(record))


def test_related_examples_cannot_leak_across_dataset_splits():
    first = _record('🧠 Ada said, "I like pears."', example_id="train-1", group_id="same-story", split="train")
    second_text = '🧠 Ada repeated, "I like pears."'
    second = _record(second_text, example_id="test-1", group_id="same-story", split="test")
    with pytest.raises(ValueError, match="group_leaks_across_splits"):
        validate_teacher_dataset_jsonl(_jsonl(first, second))


def test_duplicate_source_text_is_rejected_even_with_new_example_id():
    text = '🧠 Ada said, "I like pears."'
    first = _record(text, example_id="first")
    second = _record(text, example_id="second", group_id="second-group", split="test")
    with pytest.raises(ValueError, match="duplicate_source_text"):
        validate_teacher_dataset_jsonl(_jsonl(first, second))


def test_dataset_rejects_malformed_json_and_empty_files():
    with pytest.raises(ValueError, match="invalid_json"):
        validate_teacher_dataset_jsonl("{not-json}\n")
    with pytest.raises(ValueError, match="no_records"):
        validate_teacher_dataset_jsonl("\n  \n")


def test_committed_seed_corpus_is_valid_but_not_training_ready():
    dataset_path = Path(__file__).resolve().parents[1] / "training" / "seed" / "proposed.jsonl"
    report = validate_teacher_dataset_jsonl(dataset_path.read_text(encoding="utf-8"))

    assert report.records == 50
    assert report.proposed == 50
    assert report.accepted == 0
    assert report.train == 30
    assert report.validation == 10
    assert report.test == 10
    assert report.training_eligible == 0
    assert report.evaluation_eligible == 0
    assert report.unique_groups == 50

def test_seed_annotations_preserve_hedging_hypotheticals_and_ambiguity():
    dataset_path = Path(__file__).resolve().parents[1] / "training" / "seed" / "proposed.jsonl"
    records = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines()]
    by_id = {record["example_id"]: record for record in records}

    mina_claim = by_id["seed-005"]["extraction"]["claims"][0]
    assert mina_claim["predicate_id"] == "has_attribute"
    assert mina_claim["object_value"] == "might move to Oslo next year"
    mina_evidence = mina_claim["evidence"][0]
    assert mina_evidence["hedged"] is True
    assert mina_evidence["time_notes"] == {"expression": "next year", "resolved": False}

    ambiguous = by_id["seed-004"]["extraction"]
    assert {entity["ref"] for entity in ambiguous["entities"]} == {"maya", "zoe"}
    assert ambiguous["claims"] == []

    same_names = by_id["seed-007"]["extraction"]["entities"]
    assert len(same_names) == 2
    assert same_names[0]["name"] == same_names[1]["name"] == "Jordan"
    assert same_names[0]["ref"] != same_names[1]["ref"]

    alex_claims = by_id["seed-008"]["extraction"]["claims"]
    assert [(claim["polarity"], claim["valid_from"]) for claim in alex_claims] == [
        ("negated", "2022"),
        ("affirmed", "2024"),
    ]

    hypothetical = by_id["seed-010"]["extraction"]["claims"][0]["evidence"][0]
    assert hypothetical["mode"] == "hypothetical"

    kai_evidence = by_id["seed-009"]["extraction"]["claims"][0]["evidence"][0]
    assert kai_evidence["time_notes"] == {"expression": "On Monday", "resolved": False}


def test_unsigned_or_unknown_reviewer_metadata_never_unlocks_training():
    proposal = _record('🧠 Ada said, "I like pears."')
    forged = dict(proposal)
    forged["annotation_status"] = "accepted"
    forged["review"] = {
        "reviewer_id": "human-reviewer-1",
        "reviewed_at": "2026-12-14T12:00:00Z",
        "note": "I approve",
        "signature": "0" * 64,
    }
    with pytest.raises(ValueError, match="invalid_review_signature"):
        validate_teacher_dataset_jsonl(_jsonl(forged))

    token = "review-secret-" + "r" * 40
    signed = sign_teacher_dataset_record(
        proposal,
        reviewer_id="human-reviewer-1",
        reviewer_token=token,
        decision="accepted",
    )
    with pytest.raises(ValueError, match="invalid_review_signature"):
        validate_teacher_dataset_jsonl(_jsonl(signed), {"different-reviewer": token})


def test_review_signature_is_bound_to_the_exact_annotation():
    token = "review-secret-" + "r" * 40
    proposal = _record('🧠 Ada said, "I like pears."')
    signed = sign_teacher_dataset_record(
        proposal,
        reviewer_id="human-reviewer-1",
        reviewer_token=token,
        decision="accepted",
    )
    signed["extraction"]["claims"][0]["object_value"] = "owns a house"
    with pytest.raises(ValueError, match="invalid_review_signature"):
        validate_teacher_dataset_jsonl(_jsonl(signed), {"human-reviewer-1": token})


def test_rejected_signed_examples_are_never_training_eligible():
    token = "review-secret-" + "r" * 40
    rejected = sign_teacher_dataset_record(
        _record('🧠 Ada said, "I like pears."'),
        reviewer_id="human-reviewer-1",
        reviewer_token=token,
        decision="rejected",
    )
    report = validate_teacher_dataset_jsonl(
        _jsonl(rejected),
        {"human-reviewer-1": token},
    )
    assert report.rejected == 1
    assert report.training_eligible == 0


def test_reviewer_credentials_must_be_long_and_unique():
    from memora.teacher_dataset import validate_reviewer_tokens

    with pytest.raises(ValueError, match="between_32_and_512"):
        validate_reviewer_tokens({"reviewer": "short"})
    shared = "shared-secret-" + "x" * 40
    with pytest.raises(ValueError, match="unique"):
        validate_reviewer_tokens({"reviewer-a": shared, "reviewer-b": shared})


def test_training_export_includes_only_signed_accepted_records_for_requested_split():
    token = "review-secret-" + "r" * 40
    tokens = {"human-reviewer-1": token}

    train_record = sign_teacher_dataset_record(
        _record('🧠 Ada said, "I like pears."'),
        reviewer_id="human-reviewer-1",
        reviewer_token=token,
        decision="accepted",
    )
    validation_proposal = _record(
        '🧠 Ada said, "I like pears." Extra validation context.',
        example_id="validation-accepted",
        group_id="validation-story",
        split="validation",
    )
    validation_record = sign_teacher_dataset_record(
        validation_proposal,
        reviewer_id="human-reviewer-1",
        reviewer_token=token,
        decision="accepted",
    )
    rejected_record = sign_teacher_dataset_record(
        _record(
            '🧠 Ada said, "I like pears." Rejected alternative.',
            example_id="rejected-train",
            group_id="rejected-story",
        ),
        reviewer_id="human-reviewer-1",
        reviewer_token=token,
        decision="rejected",
    )
    proposal_record = _record(
        '🧠 Ada said, "I like pears." Still a proposal.',
        example_id="proposal-train",
        group_id="proposal-story",
    )
    source = _jsonl(train_record, validation_record, rejected_record, proposal_record)

    train_export = export_accepted_teacher_data_jsonl(
        source,
        split="train",
        reviewer_tokens=tokens,
    )
    train_rows = [json.loads(line) for line in train_export.splitlines()]
    assert len(train_rows) == 1
    assert train_rows[0]["example_id"] == "example-1"
    assert train_rows[0]["split"] == "train"
    assert train_rows[0]["input_text"] == '🧠 Ada said, "I like pears."'
    assert train_rows[0]["target"]["claims"][0]["object_value"] == "likes pears"
    assert set(train_rows[0]["target"]) == {"entities", "claims"}
    assert "review" not in train_rows[0]
    assert "signature" not in train_export

    validation_export = export_accepted_teacher_data_jsonl(
        source,
        split="validation",
        reviewer_tokens=tokens,
    )
    validation_rows = [json.loads(line) for line in validation_export.splitlines()]
    assert [row["example_id"] for row in validation_rows] == ["validation-accepted"]


def test_training_export_refuses_empty_or_invalid_splits():
    token = "review-secret-" + "r" * 40
    signed_train = sign_teacher_dataset_record(
        _record('🧠 Ada said, "I like pears."'),
        reviewer_id="human-reviewer-1",
        reviewer_token=token,
        decision="accepted",
    )
    source = _jsonl(signed_train)
    with pytest.raises(ValueError, match="no_signed_accepted_examples_in_test"):
        export_accepted_teacher_data_jsonl(
            source,
            split="test",
            reviewer_tokens={"human-reviewer-1": token},
        )
    with pytest.raises(ValueError, match="invalid_dataset_split"):
        export_accepted_teacher_data_jsonl(
            source,
            split="development",  # type: ignore[arg-type]
            reviewer_tokens={"human-reviewer-1": token},
        )



def test_dataset_rejects_duplicate_json_object_keys():
    with pytest.raises(ValueError, match="line_1_invalid_json"):
        validate_teacher_dataset_jsonl('{"schema_version":1,"schema_version":1}')


def test_dataset_rejects_nonstandard_json_constants():
    record = _record('🧠 Ada said, "I like pears."')
    encoded = json.dumps(record, ensure_ascii=False).replace('"likes pears"', "NaN")
    with pytest.raises(ValueError, match="line_1_invalid_json"):
        validate_teacher_dataset_jsonl(encoded)


def test_dataset_rejects_oversized_jsonl_lines():
    with pytest.raises(ValueError, match="line_1_exceeds_5_mib_limit"):
        validate_teacher_dataset_jsonl("x" * (5 * 1024 * 1024 + 1))


def test_dataset_rejects_excessive_line_count():
    with pytest.raises(ValueError, match="dataset_exceeds_10000_lines"):
        validate_teacher_dataset_jsonl("\n".join([" "] * 10_001))



def test_teacher_batch_two_preserves_negation_attribution_uncertainty_and_nonclaims():
    dataset_path = Path(__file__).resolve().parents[1] / "training" / "seed" / "proposed.jsonl"
    records = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines()]
    by_id = {record["example_id"]: record for record in records}

    reported = by_id["seed-012"]["extraction"]["claims"][0]["evidence"][0]
    assert reported["mode"] == "reported"
    assert [item["entity_ref"] for item in reported["attributions"]] == [None, "jules"]

    negated = by_id["seed-013"]["extraction"]["claims"][0]
    assert negated["polarity"] == "negated"

    multi_claims = by_id["seed-014"]["extraction"]["claims"]
    assert {claim["subject_ref"] for claim in multi_claims} == {"tess", "uma"}

    historical = by_id["seed-015"]["extraction"]["claims"][0]
    assert historical["valid_from"] == "2020"
    assert historical["object_value"] == "moved from Kyoto to Osaka"

    believed = by_id["seed-016"]["extraction"]["claims"][0]["evidence"][0]
    assert believed["mode"] == "believed"
    assert believed["hedged"] is True

    assert by_id["seed-017"]["extraction"]["claims"] == []
    assert by_id["seed-018"]["extraction"]["claims"] == []
    assert by_id["seed-019"]["extraction"]["claims"] == []

    hypothetical = by_id["seed-020"]["extraction"]["claims"][0]["evidence"][0]
    assert hypothetical["mode"] == "hypothetical"



def test_reviewer_token_lookup_supports_unicode_secrets_without_string_compare_errors():
    token = "秘密のレビュー担当者-" + "é" * 32
    tokens = {"reviewer-unicode": token}
    assert reviewer_id_for_token(tokens, token) == "reviewer-unicode"
    assert reviewer_id_for_token(tokens, token + "x") is None


def test_reviewer_token_lookup_rejects_non_text_input():
    with pytest.raises(ValueError, match="reviewer_token_must_be_text"):
        reviewer_id_for_token({"reviewer": "x" * 32}, None)  # type: ignore[arg-type]


def test_reviewer_credentials_have_a_bounded_length():
    with pytest.raises(ValueError, match="between_32_and_512"):
        validate_reviewer_tokens({"reviewer": "x" * 513})


def test_reviewer_environment_rejects_duplicate_json_keys(monkeypatch):
    monkeypatch.setenv(
        "MEMORA_DATASET_REVIEWER_TOKENS",
        '{"reviewer":"first-secret-123456789012345678901234567890","reviewer":"second-secret-123456789012345678901234567890"}',
    )
    with pytest.raises(ValueError, match="strict_JSON_object"):
        reviewer_tokens_from_env()


def test_reviewer_environment_rejects_nonstandard_json_constants(monkeypatch):
    monkeypatch.setenv("MEMORA_DATASET_REVIEWER_TOKENS", '{"reviewer":NaN}')
    with pytest.raises(ValueError, match="strict_JSON_object"):
        reviewer_tokens_from_env()



def test_reviewer_credentials_reject_unpaired_unicode_surrogates():
    invalid_token = "\ud800" * 32
    with pytest.raises(ValueError, match="valid_utf8"):
        validate_reviewer_tokens({"reviewer": invalid_token})
    assert reviewer_id_for_token({"reviewer": "x" * 32}, invalid_token) is None



def test_review_signing_rejects_unpaired_unicode_surrogate():
    proposal = _record('🧠 Ada said, "I like pears."')
    with pytest.raises(ValueError, match="reviewer_token_must_be_valid_utf8"):
        sign_teacher_dataset_record(
            proposal,
            reviewer_id="reviewer-one",
            reviewer_token="\ud800" * 32,
            decision="accepted",
        )



def test_teacher_batch_three_covers_relations_time_and_abstention_cases():
    dataset_path = Path(__file__).resolve().parents[1] / "training" / "seed" / "proposed.jsonl"
    records = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines()]
    by_id = {record["example_id"]: record for record in records}

    reported = by_id["seed-026"]["extraction"]["claims"][0]["evidence"][0]
    assert reported["mode"] == "reported"
    assert reported["attributions"][-1]["entity_ref"] == "mina"

    believed = by_id["seed-027"]["extraction"]["claims"][0]["evidence"][0]
    assert believed["mode"] == "believed"
    assert believed["hedged"] is True

    assert by_id["seed-029"]["extraction"]["claims"] == []
    assert by_id["seed-030"]["extraction"]["claims"] == []
    assert by_id["seed-031"]["extraction"]["claims"] == []

    historical = by_id["seed-034"]["extraction"]["claims"][0]
    assert historical["valid_to"] == "2022"
    assert historical["valid_to_precision"] == "year"

    assert len(by_id["seed-036"]["extraction"]["claims"]) == 2
    nora = by_id["seed-041"]["extraction"]["claims"][0]
    assert nora["predicate_id"] == "has_attribute"
    assert nora["object_value"] == "does not intend to join the committee"

    minutes_report = by_id["seed-039"]["extraction"]["claims"][0]["evidence"][0]
    assert minutes_report["mode"] == "reported"
    assert minutes_report["attributions"][-1]["entity_ref"] == "minutes"

    relative_time = by_id["seed-043"]["extraction"]["claims"][0]["evidence"][0]
    assert relative_time["time_notes"] == {"relative_time": "last spring"}

    yuki = by_id["seed-046"]["extraction"]["claims"][0]["evidence"][0]
    assert yuki["mode"] == "believed"
    assert yuki["hedged"] is True
    assert by_id["seed-046"]["extraction"]["claims"][0]["predicate_id"] == "has_attribute"

    hypothetical = by_id["seed-047"]["extraction"]["claims"][0]["evidence"][0]
    assert hypothetical["mode"] == "hypothetical"

    iris = by_id["seed-050"]["extraction"]["claims"][0]["evidence"][0]
    assert iris["mode"] == "reported"
    assert iris["hedged"] is True
    assert iris["time_notes"] == {"relative_time": "tomorrow"}

def test_github_owner_comment_attestation_accepts_only_exact_approved_record():
    reviewed_at = datetime(2026, 12, 16, 21, 48, 15, tzinfo=UTC)
    signed = sign_teacher_dataset_record_github_comment(
        _record('Ada said, "I like pears."'),
        reviewer_id="memorababy",
        github_comment_id=7786859211,
        reviewed_at=reviewed_at,
        note="Repository owner approved this starter annotation in PR #61.",
    )
    approval = {
        "repository": "memorababy/memorababys",
        "pull_request": 61,
        "decision": "accept",
        "reviewer_id": "memorababy",
        "record_digests": {"example-1": signed["review"]["signature"]},
    }
    comment = {
        "id": 7786859211,
        "html_url": "https://github.com/memorabababy/memorababys/pull/61#issuecomment-7786859211",
        "created_at": "2026-12-16T21:48:15Z",
        "user": {"login": "memorababy"},
        "body": (
            "Owner approval recorded.\\n\\n<!-- MEMORA-DATASET-APPROVAL-V1\\n"
            + json.dumps(approval, sort_keys=True)
            + "\\n-->"
        ),
    }
    content = _jsonl(signed)

    report = validate_teacher_dataset_jsonl(
        content,
        github_approval_comments={7786859211: comment},
    )
    assert report.accepted == 1
    assert report.training_eligible == 1

    exported = export_accepted_teacher_data_jsonl(
        content,
        split="train",
        github_approval_comments={7786859211: comment},
    )
    assert json.loads(exported)["example_id"] == "example-1"


def test_github_owner_comment_attestation_rejects_tampering_and_wrong_author():
    reviewed_at = datetime(2026, 12, 16, 21, 48, 15, tzinfo=UTC)
    signed = sign_teacher_dataset_record_github_comment(
        _record('Ada said, "I like pears."'),
        reviewer_id="memorababy",
        github_comment_id=7786859211,
        reviewed_at=reviewed_at,
        note="Repository owner approved this starter annotation in PR #61.",
    )
    approval = {
        "repository": "memorababy/memorababys",
        "pull_request": 61,
        "decision": "accept",
        "reviewer_id": "memorababy",
        "record_digests": {"example-1": signed["review"]["signature"]},
    }
    comment = {
        "id": 7786859211,
        "html_url": "https://github.com/memorabababy/memorababys/pull/61#issuecomment-7786859211",
        "created_at": "2026-12-16T21:48:15Z",
        "user": {"login": "memorababy"},
        "body": "<!-- MEMORA-DATASET-APPROVAL-V1\\n" + json.dumps(approval) + "\\n-->",
    }

    tampered = json.loads(_jsonl(signed))
    tampered["extraction"]["claims"][0]["object_value"] = "likes apples"
    with pytest.raises(ValueError, match="invalid_review_signature"):
        validate_teacher_dataset_jsonl(
            _jsonl(tampered),
            github_approval_comments={7786859211: comment},
        )

    wrong_author = {**comment, "user": {"login": "someone-else"}}
    with pytest.raises(ValueError, match="invalid_review_signature"):
        validate_teacher_dataset_jsonl(
            _jsonl(signed),
            github_approval_comments={7786859211: wrong_author},
        )


def test_github_owner_comment_review_requires_trusted_pull_request():
    proposal = _record('Ada said, "I like pears."')
    signed = sign_teacher_dataset_record_github_comment(
        proposal,
        reviewer_id="memorababy",
        github_comment_id=7786859211,
        reviewed_at=datetime(2026, 12, 16, 21, 48, 15, tzinfo=UTC),
        note="Owner approval.",
    )
    signed["review"]["github_pull_request"] = 62
    with pytest.raises(ValueError, match="github_review_repository_or_pull_request_not_trusted"):
        validate_teacher_dataset_jsonl(_jsonl(signed))

