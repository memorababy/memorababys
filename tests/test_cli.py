from __future__ import annotations

import json

from memora.cli import main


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
    assert capsys.readouterr().out.strip() == '"0.1.0"'
