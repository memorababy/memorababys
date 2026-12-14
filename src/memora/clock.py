"""UTC time helpers and an injectable clock interface."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class FixedClock:
    """A deterministic clock for tests and repeatable examples."""

    value: datetime

    def now(self) -> datetime:
        if self.value.tzinfo is None:
            raise ValueError("FixedClock requires a timezone-aware datetime")
        return self.value.astimezone(UTC)


def utc_timestamp(clock: Clock | None = None) -> str:
    """Return an ISO-8601 UTC timestamp with a Z suffix."""
    value = (clock or SystemClock()).now()
    if value.tzinfo is None:
        raise ValueError("Clock returned a naive datetime")
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
