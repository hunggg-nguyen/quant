"""Typed configuration loaded from YAML (LAB_CONFIG env or configs/default.yaml)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class RiskCfg(BaseModel):
    confidence: float = Field(default=0.99, gt=0.5, lt=1)
    horizon_days: int = Field(default=1, ge=1, le=252)
    window: int = Field(default=500, ge=30)
    mc_paths: int = Field(default=100_000, ge=1000)
    seed: int | None = 42
    bootstrap_reps: int = Field(default=500, ge=0)


class LimitsCfg(BaseModel):
    var_pct_nav: float = 0.03
    leverage: float = 2.0
    single_name: float = 0.25


class LiveCfg(BaseModel):
    interval: float = Field(default=0.25, gt=0.01)
    stale_after_s: float = 10.0
    budget_ms: float = 200.0
    heartbeat_s: float = Field(default=2.0, gt=0.01)   # republish even with no ticks (staleness)
    model_refresh_s: float = 3600.0      # 0 disables periodic covariance rebuild


class SlowCfg(BaseModel):
    enabled: bool = True
    interval: float = Field(default=10.0, gt=0.05)
    workers: int = Field(default=2, ge=1, le=16)
    paths: int = Field(default=50_000, ge=1000)
    timeout: float = 60.0


class PricingCfg(BaseModel):
    risk_free: float = 0.04
    div_yield: float = 0.0
    vol_window: int = Field(default=60, ge=10)       # realized-vol window (days) when no IV is given
    # approximate effective durations (years) for bond-ETF DV01 / rate-shock stress. Update to taste.
    durations: dict[str, float] = Field(default_factory=lambda: {
        "TLT": 16.5, "IEF": 7.5, "SHY": 1.9, "AGG": 6.2, "BND": 6.1, "LQD": 8.5, "TIP": 6.5})


class TradingCfg(BaseModel):
    allow_margin: bool = True          # False: a trade may not take cash below min_cash
    min_cash: float = 0.0


class TelemetryCfg(BaseModel):
    enabled: bool = False
    endpoint: str | None = None                       # OTLP/gRPC, e.g. http://127.0.0.1:4317
    sample: float = Field(default=0.01, ge=0, le=1)   # fraction of ticks traced end-to-end


class DataCfg(BaseModel):
    db: str = "data/lab.duckdb"
    history_days: int = 900
    overlap_days: int = 5


class Config(BaseModel):
    risk: RiskCfg = Field(default_factory=RiskCfg)
    limits: LimitsCfg = Field(default_factory=LimitsCfg)
    live: LiveCfg = Field(default_factory=LiveCfg)
    data: DataCfg = Field(default_factory=DataCfg)
    slow: SlowCfg = Field(default_factory=SlowCfg)
    pricing: PricingCfg = Field(default_factory=PricingCfg)
    trading: TradingCfg = Field(default_factory=TradingCfg)
    telemetry: TelemetryCfg = Field(default_factory=TelemetryCfg)


def load_config(path: str | Path | None = None) -> Config:
    p = Path(path or os.environ.get("LAB_CONFIG", "configs/default.yaml"))
    if not p.exists():
        return Config()
    return Config.model_validate(yaml.safe_load(p.read_text()) or {})
