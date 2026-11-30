"""Option contract keys. A position symbol like "AAPL|2027-01-15|C|250" is an option on AAPL."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime


@dataclass(frozen=True)
class OptionSpec:
    underlying: str
    expiry: date
    call: bool
    strike: float
    multiplier: float = 100.0

    @property
    def key(self) -> str:
        return f"{self.underlying}|{self.expiry.isoformat()}|{'C' if self.call else 'P'}|{self.strike:g}"

    def years(self, now: float | None = None) -> float:
        """Calendar years to expiry (expiry at 21:00 UTC ~ US close), floored at 0."""
        t = datetime.now(UTC) if now is None else datetime.fromtimestamp(now, UTC)
        exp = datetime(self.expiry.year, self.expiry.month, self.expiry.day, 21, tzinfo=UTC)
        return max((exp - t).total_seconds() / (365.25 * 86400), 0.0)


def parse_option(key: str) -> OptionSpec | None:
    """None if `key` is not an option key; raises ValueError if it looks like one but is malformed."""
    if "|" not in key:
        return None
    parts = key.split("|")
    if len(parts) != 4 or parts[2].upper() not in ("C", "P"):
        raise ValueError(f"bad option key {key!r}; expected UNDERLYING|YYYY-MM-DD|C/P|STRIKE")
    strike = float(parts[3])
    if not strike > 0:
        raise ValueError("strike must be positive")
    return OptionSpec(parts[0].upper(), date.fromisoformat(parts[1]), parts[2].upper() == "C", strike)
