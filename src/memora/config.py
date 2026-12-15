"""Runtime configuration for MEMORA's local foundation."""

from __future__ import annotations

import hmac
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON objects must not contain duplicate keys")
        result[key] = value
    return result


@dataclass(frozen=True, slots=True)
class Settings:
    """Settings read once at process startup.

    The defaults deliberately keep the first release local and synthetic-only.
    """

    database_path: Path = Path("data/memora.sqlite3")
    namespace: str = "default"
    busy_timeout_ms: int = 5_000
    sqlite_cache_kib: int = 8_000
    max_in_flight: int = 4
    max_text_chars: int = 100_000
    backup_retention_days: int = 30
    synthetic_only: bool = True
    # Each tuple is (trusted operator ID, long bearer token). Secrets are read
    # from the environment and are never stored in SQLite or the public repo.
    redaction_operator_tokens: tuple[tuple[str, str], ...] = ()
    # Independent API client secrets; never reused as operator identities.
    api_access_tokens: tuple[tuple[str, str], ...] = ()

    def validate(self) -> None:
        integer_settings = (
            ("busy_timeout_ms", self.busy_timeout_ms),
            ("sqlite_cache_kib", self.sqlite_cache_kib),
            ("max_in_flight", self.max_in_flight),
            ("max_text_chars", self.max_text_chars),
            ("backup_retention_days", self.backup_retention_days),
        )
        for name, value in integer_settings:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.busy_timeout_ms < 0 or self.busy_timeout_ms > 60_000:
            raise ValueError("busy_timeout_ms must be between 0 and 60000")
        if self.sqlite_cache_kib <= 0 or self.sqlite_cache_kib > 256 * 1024:
            raise ValueError("sqlite_cache_kib must be between 1 KiB and 256 MiB")
        if self.max_in_flight < 1 or self.max_in_flight > 4:
            raise ValueError("max_in_flight must be between 1 and 4")
        if self.max_text_chars < 1 or self.max_text_chars > 100_000:
            raise ValueError("max_text_chars must be between 1 and 100000")
        if (
            isinstance(self.backup_retention_days, bool)
            or not isinstance(self.backup_retention_days, int)
            or not 1 <= self.backup_retention_days <= 36_500
        ):
            raise ValueError("backup_retention_days must be between 1 and 36500")
        if not isinstance(self.namespace, str) or not self.namespace.strip():
            raise ValueError("namespace must be a non-blank string")

        seen_api_clients: set[str] = set()
        seen_api_tokens: set[str] = set()
        for client_id, token in self.api_access_tokens:
            if not isinstance(client_id, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", client_id):
                raise ValueError("API client IDs must be opaque 1-128 character identifiers")
            if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,512}", token):
                raise ValueError("API access tokens must contain 32-512 URL-safe characters")
            if client_id in seen_api_clients or token in seen_api_tokens:
                raise ValueError("API client IDs and tokens must be unique")
            seen_api_clients.add(client_id)
            seen_api_tokens.add(token)
        if self.redaction_operator_tokens and len(self.redaction_operator_tokens) < 2:
            raise ValueError("redaction API requires at least two distinct operator credentials")
        seen_operators: set[str] = set()
        seen_tokens: set[str] = set()
        for operator, token in self.redaction_operator_tokens:
            if not isinstance(operator, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", operator):
                raise ValueError("redaction operator IDs must be opaque 1-128 character identifiers")
            if not isinstance(token, str) or len(token) < 32:
                raise ValueError("redaction operator tokens must contain at least 32 characters")
            if operator in seen_operators or token in seen_tokens:
                raise ValueError("redaction operator IDs and tokens must be unique")
            seen_operators.add(operator)
            seen_tokens.add(token)
        if seen_api_tokens.intersection(seen_tokens):
            raise ValueError("API and redaction credentials must use different secrets")

    def client_for_api_token(self, token: str) -> str | None:
        """Resolve a trusted API client identity using constant-time comparisons."""
        try:
            candidate = token.encode("ascii")
        except UnicodeEncodeError:
            return None
        matched_client: str | None = None
        for client_id, configured_token in self.api_access_tokens:
            if hmac.compare_digest(candidate, configured_token.encode("ascii")):
                matched_client = client_id
        return matched_client

    def operator_for_redaction_token(self, token: str) -> str | None:
        """Return the trusted operator ID for a configured token, if any."""
        try:
            candidate = token.encode("utf-8")
        except UnicodeEncodeError:
            return None
        matched_operator: str | None = None
        for operator, configured_token in self.redaction_operator_tokens:
            if hmac.compare_digest(candidate, configured_token.encode("utf-8")):
                matched_operator = operator
        return matched_operator

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from environment variables without external packages."""
        db_value = os.getenv("MEMORA_DATABASE", "data/memora.sqlite3")
        raw_tokens = os.getenv("MEMORA_REDACTION_OPERATOR_TOKENS", "{}")
        try:
            parsed_tokens = json.loads(raw_tokens, object_pairs_hook=_unique_json_object)
        except ValueError as exc:
            raise ValueError("MEMORA_REDACTION_OPERATOR_TOKENS must be a JSON object with unique keys") from exc
        if not isinstance(parsed_tokens, dict):
            raise ValueError("MEMORA_REDACTION_OPERATOR_TOKENS must be a JSON object")

        token_pairs: list[tuple[str, str]] = []
        for operator, token in parsed_tokens.items():
            if not isinstance(operator, str) or not isinstance(token, str):
                raise ValueError("redaction operator IDs and tokens must be strings")
            token_pairs.append((operator, token))

        raw_api_tokens = os.getenv("MEMORA_API_ACCESS_TOKENS", "{}")
        try:
            parsed_api_tokens = json.loads(raw_api_tokens, object_pairs_hook=_unique_json_object)
        except ValueError as exc:
            raise ValueError("MEMORA_API_ACCESS_TOKENS must be a JSON object with unique keys") from exc
        if not isinstance(parsed_api_tokens, dict) or any(
            not isinstance(client_id, str) or not isinstance(token, str)
            for client_id, token in parsed_api_tokens.items()
        ):
            raise ValueError("MEMORA_API_ACCESS_TOKENS must be a JSON object mapping client IDs to secrets")

        settings = cls(
            database_path=Path(db_value).expanduser(),
            namespace=os.getenv("MEMORA_NAMESPACE", "default"),
            busy_timeout_ms=int(os.getenv("MEMORA_BUSY_TIMEOUT_MS", "5000")),
            sqlite_cache_kib=int(os.getenv("MEMORA_SQLITE_CACHE_KIB", "8000")),
            max_in_flight=int(os.getenv("MEMORA_MAX_IN_FLIGHT", "4")),
            max_text_chars=int(os.getenv("MEMORA_MAX_TEXT_CHARS", "100000")),
            backup_retention_days=int(os.getenv("MEMORA_BACKUP_RETENTION_DAYS", "30")),
            # The v0 database also enforces this rule in SQLite. This setting is
            # descriptive; it is intentionally not a switch to accept real data.
            synthetic_only=True,
            redaction_operator_tokens=tuple(sorted(token_pairs)),
            api_access_tokens=tuple(sorted(parsed_api_tokens.items())),
        )
        settings.validate()
        return settings
