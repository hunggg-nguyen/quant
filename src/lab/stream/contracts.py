"""Message contracts (versioned). Plain dataclasses now; Protobuf when the Kafka backbone lands."""
from __future__ import annotations

from dataclasses import dataclass, field

SCHEMA_V = 1


@dataclass(frozen=True)
class Tick:
    instrument: str
    price: float
    size: float
    exchange_ts: float          # epoch seconds, from the venue
    recv_ts: float              # epoch seconds, when we received it
    source: str
    seq: int = 0                # per-source sequence, 0 if unavailable
    trade_id: str | None = None
    delayed: bool = False
    epoch: int = 0              # leader fencing token (0 = unfenced)
    traceparent: str | None = None   # W3C trace context when this tick was sampled
    schema_v: int = SCHEMA_V


@dataclass(frozen=True)
class RiskSnapshot:
    portfolio: str
    seq: int
    computed_at: float
    as_of_px_ts: float          # newest tick that contributed
    nav: float
    gross: float
    pnl_since_start: float
    pnl_vs_close: float
    var: dict[str, float]       # method -> VaR as fraction of NAV
    es: dict[str, float]
    var_abs: dict[str, float]
    top_contrib: dict[str, float]
    stale: dict[str, float]     # instrument -> age seconds (only stale ones)
    static: list[str]           # instruments with no live feed (priced at last close)
    unreliable: bool
    degraded: bool
    compute_ms: float
    latency_ms: float           # newest contributing tick recv_ts -> computed_at
    breaches: list[str] = field(default_factory=list)
    positions: dict[str, dict[str, float]] = field(default_factory=dict)
    cov_version: int = 0
    prices: dict[str, float] = field(default_factory=dict)
    greeks: dict[str, float] = field(default_factory=dict)
    traceparent: str | None = None
    closed: list[str] = field(default_factory=list)       # live symbols whose market is closed (not stale)
    schema_v: int = SCHEMA_V


@dataclass(frozen=True)
class Bar:
    instrument: str
    freq_s: int
    ts_open: float
    open: float
    high: float
    low: float
    close: float
    volume: float
    n_ticks: int
    revision: int = 0            # >0 => correction after a late tick
    synthetic: bool = False      # carried-forward gap bar
    schema_v: int = SCHEMA_V


@dataclass(frozen=True)
class SlowSnapshot:
    portfolio: str
    seq: int
    computed_at: float
    model_version: int
    nav: float
    var: dict[str, float]        # method -> VaR fraction (monte_carlo, fhs, evt)
    es: dict[str, float]
    comp_es: dict[str, float]    # historical component ES ($)
    tail: dict[str, float]       # EVT xi/beta
    errors: dict[str, str]
    compute_ms: float
    schema_v: int = SCHEMA_V


@dataclass(frozen=True)
class Alert:
    alert_id: str
    portfolio: str
    rule: str
    severity: str
    state: str                   # open | acked | resolved
    value: float
    threshold: float
    since: float
    last_seen: float
    schema_v: int = SCHEMA_V
