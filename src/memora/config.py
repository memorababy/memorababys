"""Runtime configuration for MEMORA's local foundation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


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

    def validate(self) -> None:
        if self.busy_timeout_ms < 0 or self.busy_timeout_ms > 60_000:
            raise ValueError("busy_timeout_ms must be between 0 and 60000")
        if self.sqlite_cache_kib <= 0 or self.sqlite_cache_kib > 256 * 1024:
            raise ValueError("sqlite_cache_kib must be between 1 KiB and 256 MiB")
        if self.max_in_flight < 1 or self.max_in_flight > 4:
            raise ValueError("max_in_flight must be between 1 and 4")
        if self.max_text_chars < 1 or self.max_text_chars > 100_000:
            raise ValueError("max_text_chars must be between 1 and 100000")
        if self.backup_retention_days < 1:
            raise ValueError("backup_retention_days must be positive")
        if not self.namespace.strip():
            raise ValueError("namespace must not be blank")

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from environment variables without external packages."""
        db_value = os.getenv("MEMORA_DATABASE", "data/memora.sqlite3")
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
        )
        settings.validate()
        return settings
