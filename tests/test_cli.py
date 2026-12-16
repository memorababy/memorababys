from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from memora.cli import main
from memora.config import Settings
from memora.ingest import ingest_text
from memora.redaction import execute_redaction, plan_redaction
from memora.startup import initialize
from memora.storage.db import connect


def test_cli_init_then_check_uses_requested_database(tmp_path, monkeypatch, capsys):
    database_path = tmp_path / "cli.sqlite3"

    monkeypatch.setattr("sys.argv", ["memora", "--database", str(database_path), "init-db"])
    assert main() == 0
    initialized = json.loads(capsys.readouterr().out)
    assert initialized["status"] == "ok"
    assert initialized["integrity"]["ok"] is True
    assert database_path.exists()

    monkeypatch.setattr("sys.argv", ["memora", "--database", str(database_path), "check"])
    assert main() == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked == {"ok": True, "problems": []}


def test_cli_version_is_machine_readable(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["memora", "version"])
    assert main() == 0
    assert capsys.readouterr().out.strip() == "0.1.0"


def test_cli_redaction_prompts_for_distinct_operator_tokens(tmp_path, monkeypatch, capsys):
    from memora.config import Settings
    from memora.ingest import ingest_text
    from memora.storage.db import connect

    database_path = tmp_path / "cli-redaction.sqlite3"
    settings = Settings(database_path=database_path, namespace="cli-redaction")
    monkeypatch.setenv("MEMORA_NAMESPACE", "cli-redaction")
    requester_token = "r" * 40
    approver_token = "a" * 40
    export_token = requester_token
    monkeypatch.setenv(
        "MEMORA_REDACTION_OPERATOR_TOKENS",
        '{"requester":"' + requester_token + '","approver":"' + approver_token + '"}',
    )
    from memora.startup import initialize

    initialize(database_path, settings)
    with connect(database_path, settings) as connection:
        episode = ingest_text(connection, settings, "Synthetic CLI memory.")  # type: ignore[arg-type]
        episode_id = episode.episode_id

    supplied_tokens = iter([requester_token, approver_token, export_token])
    monkeypatch.setattr("memora.cli.getpass.getpass", lambda _prompt: next(supplied_tokens))

    monkeypatch.setattr("sys.argv", [
        "memora", "--database", str(database_path), "redaction-plan",
        "--target-kind", "episode", "--target-id", episode_id,
        "--reason-code", "subject_request",
    ])
    assert main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "planned"

    monkeypatch.setattr("sys.argv", [
        "memora", "--database", str(database_path), "redaction-execute",
        "--redaction-id", plan["redaction_id"],
        "--expected-plan-sha256", plan["plan_sha256"],
    ])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed"

    ledger = tmp_path / "redactions.jsonl"
    monkeypatch.setattr("sys.argv", [
        "memora", "--database", str(database_path), "redaction-export-ledger", "--output", str(ledger),
    ])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["entries"] == 1
    assert ledger.exists()
    assert "Synthetic CLI memory" not in ledger.read_text(encoding="utf-8")


def test_cli_redaction_refuses_unconfigured_credentials(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MEMORA_REDACTION_OPERATOR_TOKENS", "{}")
    monkeypatch.setattr("sys.argv", [
        "memora", "--database", str(tmp_path / "disabled.sqlite3"), "redaction-export-ledger",
        "--output", str(tmp_path / "ledger.jsonl"),
    ])
    assert main() == 2
    assert json.loads(capsys.readouterr().err) == {"status": "error", "code": "RedactionError"}


def test_cli_validates_teacher_dataset_without_initializing_a_database(tmp_path, monkeypatch, capsys):
    import hashlib

    text = "Synthetic note with no claims."
    record = {
        "schema_version": 1,
        "example_id": "cli-seed-1",
        "group_id": "cli-seed-group-1",
        "split": "train",
        "synthetic": True,
        "source_text": text,
        "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "teacher_id": "gpt-6",
        "teacher_version": "proposal-v1",
        "annotation_status": "proposed",
        "review": None,
        "extraction": {
            "extractor_name": "gpt-6.teacher",
            "extractor_version": "proposal-v1",
            "entities": [],
            "claims": [],
        },
    }
    dataset_path = tmp_path / "proposed.jsonl"
    dataset_path.write_text(json.dumps(record) + chr(10), encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        ["memora", "teacher-data-validate", "--input", str(dataset_path)],
    )
    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["records"] == 1
    assert report["proposed"] == 1
    assert report["training_eligible"] == 0


def test_cli_signed_review_requires_token_and_writes_verifiable_decision(tmp_path, monkeypatch, capsys):
    reviewer_token = "private-reviewer-token-" + "r" * 40
    monkeypatch.setenv(
        "MEMORA_DATASET_REVIEWER_TOKENS",
        json.dumps({"reviewer-one": reviewer_token}),
    )
    monkeypatch.setattr("memora.cli.getpass.getpass", lambda _prompt: reviewer_token)
    monkeypatch.setattr("builtins.input", lambda _prompt: "a")

    text = "Synthetic example with no extracted claims.\u2028Another sentence."
    record = {
        "schema_version": 1,
        "example_id": "review-cli-1",
        "group_id": "review-cli-group-1",
        "split": "train",
        "synthetic": True,
        "source_text": text,
        "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "teacher_id": "gpt-6",
        "teacher_version": "proposal-v1",
        "annotation_status": "proposed",
        "review": None,
        "extraction": {
            "extractor_name": "gpt-6.teacher",
            "extractor_version": "proposal-v1",
            "entities": [],
            "claims": [],
        },
    }
    source_path = tmp_path / "proposed.jsonl"
    output_path = tmp_path / "reviewed" / "accepted.jsonl"
    source_path.write_text(json.dumps(record, ensure_ascii=False) + chr(10), encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        [
            "memora",
            "teacher-data-review",
            "--input",
            str(source_path),
            "--output",
            str(output_path),
        ],
    )
    assert main() == 0
    captured = capsys.readouterr()
    summary_start = captured.out.rfind('{\n  "reviewed_this_session"')
    assert summary_start >= 0
    summary = json.loads(captured.out[summary_start:])
    assert summary["reviewed_this_session"] == 1
    assert summary["accepted"] == 1
    assert summary["training_eligible"] == 1
    assert source_path.read_text(encoding="utf-8").strip() == json.dumps(record, ensure_ascii=False)

    output = output_path.read_text(encoding="utf-8")
    from memora.teacher_dataset import validate_teacher_dataset_jsonl

    validated = validate_teacher_dataset_jsonl(output, {"reviewer-one": reviewer_token})
    assert validated.training_eligible == 1
    signed = json.loads(output)
    assert signed["review"]["reviewer_id"] == "reviewer-one"
    assert len(signed["review"]["signature"]) == 64


def test_cli_signed_review_fails_closed_without_reviewer_credentials(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MEMORA_DATASET_REVIEWER_TOKENS", "{}")
    source_path = tmp_path / "proposed.jsonl"
    source_path.write_text("{}" + chr(10), encoding="utf-8")
    output_path = tmp_path / "reviewed.jsonl"
    monkeypatch.setattr(
        "sys.argv",
        ["memora", "teacher-data-review", "--input", str(source_path), "--output", str(output_path)],
    )
    assert main() == 2
    assert json.loads(capsys.readouterr().err)["code"] == "dataset_review_failed"
    assert not output_path.exists()


def test_cli_training_export_requires_signed_accepted_records(tmp_path, monkeypatch, capsys):
    import hashlib

    from memora.teacher_dataset import sign_teacher_dataset_record

    reviewer_token = "private-reviewer-token-" + "r" * 40
    monkeypatch.setenv(
        "MEMORA_DATASET_REVIEWER_TOKENS",
        json.dumps({"reviewer-one": reviewer_token}),
    )
    source_text = "Synthetic approved training example.\u2028Second sentence."
    proposal = {
        "schema_version": 1,
        "example_id": "export-cli-1",
        "group_id": "export-cli-group-1",
        "split": "train",
        "synthetic": True,
        "source_text": source_text,
        "source_sha256": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        "teacher_id": "gpt-6",
        "teacher_version": "proposal-v1",
        "annotation_status": "proposed",
        "review": None,
        "extraction": {
            "extractor_name": "gpt-6.teacher",
            "extractor_version": "proposal-v1",
            "entities": [],
            "claims": [],
        },
    }
    signed = sign_teacher_dataset_record(
        proposal,
        reviewer_id="reviewer-one",
        reviewer_token=reviewer_token,
        decision="accepted",
    )
    source_path = tmp_path / "reviewed.jsonl"
    output_path = tmp_path / "training" / "train.jsonl"
    source_path.write_text(json.dumps(signed, ensure_ascii=False) + chr(10), encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        [
            "memora",
            "teacher-data-export",
            "--input",
            str(source_path),
            "--output",
            str(output_path),
            "--split",
            "train",
        ],
    )
    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "ok"
    assert report["records"] == 1
    assert report["split"] == "train"
    exported = output_path.read_text(encoding="utf-8")
    row = json.loads(exported)
    assert row["input_text"] == source_text
    assert row["example_id"] == "export-cli-1"
    assert "review" not in row
    assert "signature" not in exported



def test_cli_training_export_refuses_to_overwrite_existing_output(tmp_path, monkeypatch, capsys):
    from memora.teacher_dataset import sign_teacher_dataset_record

    reviewer_token = "private-reviewer-token-" + "r" * 40
    monkeypatch.setenv(
        "MEMORA_DATASET_REVIEWER_TOKENS",
        json.dumps({"reviewer-one": reviewer_token}),
    )
    source_text = "Synthetic approved training example."
    proposal = {
        "schema_version": 1,
        "example_id": "export-no-clobber-1",
        "group_id": "export-no-clobber-group-1",
        "split": "train",
        "synthetic": True,
        "source_text": source_text,
        "source_sha256": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        "teacher_id": "gpt-6",
        "teacher_version": "proposal-v1",
        "annotation_status": "proposed",
        "review": None,
        "extraction": {
            "extractor_name": "gpt-6.teacher",
            "extractor_version": "proposal-v1",
            "entities": [],
            "claims": [],
        },
    }
    signed = sign_teacher_dataset_record(
        proposal,
        reviewer_id="reviewer-one",
        reviewer_token=reviewer_token,
        decision="accepted",
    )
    source_path = tmp_path / "reviewed.jsonl"
    output_path = tmp_path / "train.jsonl"
    source_path.write_text(json.dumps(signed) + chr(10), encoding="utf-8")
    original_output = "preserve this previous export exactly"
    output_path.write_text(original_output, encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "memora",
            "teacher-data-export",
            "--input",
            str(source_path),
            "--output",
            str(output_path),
            "--split",
            "train",
        ],
    )

    assert main() == 2
    error = json.loads(capsys.readouterr().err)
    assert error["code"] == "dataset_export_failed"
    assert error["detail"] == "export_output_already_exists"
    assert output_path.read_text(encoding="utf-8") == original_output



def test_cli_review_refuses_to_overwrite_existing_output(tmp_path, monkeypatch, capsys):
    reviewer_token = "private-reviewer-token-" + "r" * 40
    monkeypatch.setenv(
        "MEMORA_DATASET_REVIEWER_TOKENS",
        json.dumps({"reviewer-one": reviewer_token}),
    )
    monkeypatch.setattr("memora.cli.getpass.getpass", lambda _prompt: reviewer_token)
    source_path = tmp_path / "proposed.jsonl"
    source_path.write_text("{}" + chr(10), encoding="utf-8")
    output_path = tmp_path / "reviewed.jsonl"
    original_output = "keep this existing file unchanged"
    output_path.write_text(original_output, encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        ["memora", "teacher-data-review", "--input", str(source_path), "--output", str(output_path)],
    )

    assert main() == 2
    error = json.loads(capsys.readouterr().err)
    assert error["code"] == "dataset_review_failed"
    assert error["detail"] == "review_output_already_exists"
    assert output_path.read_text(encoding="utf-8") == original_output



def test_cli_student_evaluation_refuses_unreviewed_seed_labels(tmp_path, monkeypatch, capsys):
    dataset_path = Path(__file__).parents[1] / "training" / "seed" / "proposed.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_path.write_text("", encoding="utf-8")
    monkeypatch.setenv("MEMORA_DATASET_REVIEWER_TOKENS", "{}")
    monkeypatch.setattr(
        "sys.argv",
        [
            "memora",
            "teacher-data-evaluate",
            "--dataset",
            str(dataset_path),
            "--predictions",
            str(predictions_path),
            "--split",
            "test",
        ],
    )

    assert main() == 2
    error = json.loads(capsys.readouterr().err)
    assert error["code"] == "teacher_evaluation_failed"
    assert error["detail"] == "no_signed_accepted_examples_in_test_split"



def test_cli_teacher_review_filters_split_and_limits_session(tmp_path, monkeypatch, capsys):
    token = "batch-review-secret-" + "b" * 40
    dataset_path = Path(__file__).parents[1] / "training" / "seed" / "proposed.jsonl"
    output_path = tmp_path / "reviewed-test.jsonl"
    monkeypatch.setenv("MEMORA_DATASET_REVIEWER_TOKENS", json.dumps({"reviewer-batch": token}))
    monkeypatch.setattr("memora.cli.getpass.getpass", lambda _prompt: token)
    monkeypatch.setattr("builtins.input", lambda _prompt: "a")
    monkeypatch.setattr(
        "sys.argv",
        [
            "memora",
            "teacher-data-review",
            "--input",
            str(dataset_path),
            "--output",
            str(output_path),
            "--split",
            "test",
            "--limit",
            "1",
        ],
    )

    assert main() == 0
    output = capsys.readouterr().out
    report_start = output.rfind('{\n  "reviewed_this_session"')
    report = json.loads(output[report_start:])
    records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]

    assert report["presented_this_session"] == 1
    assert report["reviewed_this_session"] == 1
    accepted = [record for record in records if record["annotation_status"] == "accepted"]
    assert len(accepted) == 1
    assert accepted[0]["split"] == "test"
    assert sum(record["annotation_status"] == "accepted" for record in records if record["split"] != "test") == 0



def test_atomic_dataset_publication_rejects_destination_created_after_precheck(tmp_path):
    from memora.cli import _publish_new_file

    temporary_path = tmp_path / ".dataset.tmp"
    output_path = tmp_path / "dataset.jsonl"
    temporary_path.write_text("new reviewed data", encoding="utf-8")
    output_path.write_text("concurrent writer's data", encoding="utf-8")

    with pytest.raises(ValueError, match="review_output_already_exists"):
        _publish_new_file(temporary_path, output_path, conflict_error="review_output_already_exists")

    assert output_path.read_text(encoding="utf-8") == "concurrent writer's data"
    assert temporary_path.read_text(encoding="utf-8") == "new reviewed data"


def test_cli_verified_backup_restore_and_retention(tmp_path, monkeypatch, capsys):
    database_path = tmp_path / "cli-backup.sqlite3"
    backup_directory = tmp_path / "backups"

    monkeypatch.setattr(
        "sys.argv",
        [
            "memora", "--database", str(database_path),
            "backup-create", "--directory", str(backup_directory),
        ],
    )
    assert main() == 0
    created = json.loads(capsys.readouterr().out)
    backup_path = Path(created["path"])
    assert backup_path.is_file()
    assert created["integrity"]["ok"] is True

    monkeypatch.setattr(
        "sys.argv", ["memora", "backup-verify", "--input", str(backup_path)]
    )
    assert main() == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["sha256"] == created["sha256"]

    restored_path = tmp_path / "restored.sqlite3"
    monkeypatch.setattr(
        "sys.argv",
        ["memora", "backup-restore", "--input", str(backup_path), "--output", str(restored_path)],
    )
    assert main() == 0
    restored = json.loads(capsys.readouterr().out)
    assert restored["integrity"]["ok"] is True
    assert restored_path.is_file()

    old_time = backup_path.stat().st_mtime - 60 * 60 * 24 * 40
    os.utime(backup_path, (old_time, old_time))
    monkeypatch.setattr(
        "sys.argv",
        ["memora", "backup-prune", "--directory", str(backup_directory), "--retention-days", "30"],
    )
    assert main() == 0
    pruned = json.loads(capsys.readouterr().out)
    assert pruned["removed"] == [backup_path.name]
    assert not backup_path.exists()


def test_cli_finalizes_a_pending_redaction(tmp_path, monkeypatch, capsys):
    database_path = tmp_path / "pending.sqlite3"
    secret = "x" * 48
    settings = Settings(
        database_path=database_path,
        redaction_operator_tokens=(("operator", secret), ("other", "y" * 48)),
    )
    initialize(database_path, settings)
    connection = connect(database_path, settings)
    episode_id = ingest_text(connection, settings, "Synthetic pending scrub fixture.").episode_id
    connection.execute("BEGIN")
    plan = plan_redaction(
        connection, settings, "episode", episode_id, "subject_request", "requester"
    )
    execution = execute_redaction(
        connection, settings, plan.redaction_id, plan.plan_sha256, "approver"
    )
    assert execution.scrub_pending is True
    connection.commit()
    connection.close()

    monkeypatch.setenv(
        "MEMORA_REDACTION_OPERATOR_TOKENS",
        json.dumps({"operator": secret, "other": "y" * 48}),
    )
    monkeypatch.setattr("memora.cli.getpass.getpass", lambda _prompt: secret)
    monkeypatch.setattr(
        "sys.argv",
        ["memora", "--database", str(database_path),
         "redaction-finalize-scrub", "--redaction-id", plan.redaction_id],
    )

    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["scrub_pending"] is False
    assert result["scrubbed_at"] is not None


def test_cli_builds_gpt_teacher_prompt_and_imports_candidates(tmp_path, monkeypatch, capsys):
    source_text = "Synthetic question with no asserted facts."
    record = {
        "schema_version": 1,
        "example_id": "cli-teacher-1",
        "group_id": "cli-teacher-group",
        "split": "train",
        "synthetic": True,
        "source_text": source_text,
        "source_sha256": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        "teacher_id": "seed-teacher",
        "teacher_version": "seed-v1",
        "annotation_status": "proposed",
        "review": None,
        "extraction": {
            "extractor_name": "seed.teacher",
            "extractor_version": "seed-v1",
            "entities": [],
            "claims": [],
        },
    }
    dataset_path = tmp_path / "proposed.jsonl"
    manifest_path = tmp_path / "train-prompt.json"
    candidates_path = tmp_path / "gpt-output.jsonl"
    imported_path = tmp_path / "proposed-updated.jsonl"
    dataset_path.write_text(json.dumps(record) + chr(10), encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        [
            "memora",
            "teacher-data-prompt",
            "--input",
            str(dataset_path),
            "--output",
            str(manifest_path),
            "--split",
            "train",
            "--limit",
            "1",
        ],
    )
    assert main() == 0
    prompt_report = json.loads(capsys.readouterr().out)
    assert prompt_report["tasks"] == 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "extraction" not in manifest["tasks"][0]

    candidates_path.write_text(
        json.dumps({
            "example_id": record["example_id"],
            "source_sha256": record["source_sha256"],
            "entities": [],
            "claims": [],
        }) + chr(10),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "memora",
            "teacher-data-import",
            "--input",
            str(dataset_path),
            "--manifest",
            str(manifest_path),
            "--candidates",
            str(candidates_path),
            "--output",
            str(imported_path),
        ],
    )
    assert main() == 0
    import_report = json.loads(capsys.readouterr().out)
    assert import_report["imported"] == 1
    imported = json.loads(imported_path.read_text(encoding="utf-8"))
    assert imported["annotation_status"] == "proposed"
    assert imported["review"] is None
    assert imported["teacher_id"] == "gpt-6"


def test_cli_teacher_prompt_and_import_never_overwrite_existing_files(tmp_path, monkeypatch, capsys):
    source_text = "Synthetic source with no claim."
    record = {
        "schema_version": 1,
        "example_id": "cli-teacher-2",
        "group_id": "cli-teacher-group-2",
        "split": "train",
        "synthetic": True,
        "source_text": source_text,
        "source_sha256": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        "teacher_id": "seed-teacher",
        "teacher_version": "seed-v1",
        "annotation_status": "proposed",
        "review": None,
        "extraction": {
            "extractor_name": "seed.teacher",
            "extractor_version": "seed-v1",
            "entities": [],
            "claims": [],
        },
    }
    dataset_path = tmp_path / "proposed.jsonl"
    output_path = tmp_path / "prompt.json"
    dataset_path.write_text(json.dumps(record) + chr(10), encoding="utf-8")
    original_output = "keep this file"

    output_path.write_text(original_output, encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "memora",
            "teacher-data-prompt",
            "--input",
            str(dataset_path),
            "--output",
            str(output_path),
            "--split",
            "train",
        ],
    )
    assert main() == 2
    assert json.loads(capsys.readouterr().err)["code"] == "teacher_prompt_failed"
    assert output_path.read_text(encoding="utf-8") == original_output

def test_cli_teacher_prompt_offset_selects_next_pending_batch(tmp_path, monkeypatch, capsys):
    records = []
    for index in range(3):
        source_text = f"Synthetic prompt sample {index}."
        records.append({
            "schema_version": 1,
            "example_id": f"cli-prompt-{index}",
            "group_id": f"cli-prompt-group-{index}",
            "split": "train",
            "synthetic": True,
            "source_text": source_text,
            "source_sha256": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
            "teacher_id": "initial-proposal",
            "teacher_version": "seed-v1",
            "annotation_status": "proposed",
            "review": None,
            "extraction": {
                "extractor_name": "seed.teacher",
                "extractor_version": "seed-v1",
                "entities": [],
                "claims": [],
            },
        })

    dataset_path = tmp_path / "proposed.jsonl"
    dataset_path.write_text(
        "".join(json.dumps(record) + chr(10) for record in records),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "batch-002.json"
    monkeypatch.setattr("sys.argv", [
        "memora",
        "teacher-data-prompt",
        "--input", str(dataset_path),
        "--output", str(manifest_path),
        "--split", "train",
        "--offset", "1",
        "--limit", "1",
    ])

    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert report["offset"] == 1
    assert report["tasks"] == 1
    assert [task["example_id"] for task in manifest["tasks"]] == ["cli-prompt-1"]

def test_cli_exports_gpt_teacher_candidates_with_source_label(tmp_path, monkeypatch, capsys):
    def record(example_id: str, text: str, teacher_version: str) -> dict:
        return {
            "schema_version": 1,
            "example_id": example_id,
            "group_id": f"group-{example_id}",
            "split": "train",
            "synthetic": True,
            "source_text": text,
            "source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "teacher_id": "gpt-6",
            "teacher_version": teacher_version,
            "annotation_status": "proposed",
            "review": None,
            "extraction": {
                "extractor_name": "gpt-6.teacher",
                "extractor_version": teacher_version,
                "entities": [],
                "claims": [],
            },
        }

    source = tmp_path / "teacher-dataset.jsonl"
    source.write_text(
        json.dumps(record("teacher-1", "GPT-6 annotation.", "gpt-6-prompt-v1")) + chr(10)
        + json.dumps(record("seed-1", "Original seed proposal.", "proposal-v3")) + chr(10),
        encoding="utf-8",
    )
    output = tmp_path / "teacher-train.jsonl"
    monkeypatch.setattr("sys.argv", [
        "memora",
        "teacher-data-export-candidates",
        "--input", str(source),
        "--output", str(output),
        "--split", "train",
    ])

    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    exported = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert report["status"] == "ok"
    assert report["records"] == 1
    assert report["supervision_source"] == "teacher_generated"
    assert exported[0]["example_id"] == "teacher-1"
    assert exported[0]["teacher_version"] == "gpt-6-prompt-v1"
    assert exported[0]["supervision_source"] == "teacher_generated"

