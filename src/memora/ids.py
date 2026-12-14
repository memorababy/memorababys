"""Small dependency-free, time-sortable identifiers (ULID-compatible shape)."""

from __future__ import annotations

import secrets
import time

_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_MAX_TIMESTAMP = (1 << 48) - 1


def _encode_base32(value: int, length: int) -> str:
    chars = ["0"] * length
    for index in range(length - 1, -1, -1):
        chars[index] = _ALPHABET[value & 31]
        value >>= 5
    if value:
        raise ValueError("value does not fit requested base32 length")
    return "".join(chars)


def new_id(prefix: str, *, timestamp_ms: int | None = None) -> str:
    """Create a prefixed 26-character sortable ID.

    The first 10 characters encode milliseconds since the Unix epoch; the
    remaining 16 encode 80 cryptographically random bits.
    """
    clean_prefix = prefix.strip().lower()
    if not clean_prefix or not clean_prefix.replace("_", "").isalnum():
        raise ValueError("prefix must contain only letters, numbers and underscores")
    millis = int(time.time_ns() // 1_000_000) if timestamp_ms is None else timestamp_ms
    if not 0 <= millis <= _MAX_TIMESTAMP:
        raise ValueError("timestamp_ms is outside the 48-bit ULID range")
    value = (millis << 80) | secrets.randbits(80)
    return f"{clean_prefix}_{_encode_base32(value, 26)}"
