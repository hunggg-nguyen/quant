"""Alert engine: debounce + hysteresis so oscillating metrics can't flap; ack + dedupe."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace

from lab.stream.contracts import Alert, RiskSnapshot


@dataclass
class Rule:
    name: str
    threshold: float
    severity: str = "warning"
    hysteresis: float = 0.10     # resolve only when value < threshold * (1 - hysteresis)
    debounce_n: int = 3          # consecutive breaching snapshots required to open


@dataclass
class _State:
    breaches: int = 0
    clears: int = 0
    alert: Alert | None = None


@dataclass
class AlertEngine:
    rules: list[Rule]
    state: dict[tuple[str, str], _State] = field(default_factory=dict)
    overrides: dict[str, list[Rule]] = field(default_factory=dict)   # portfolio -> its own rules

    def set_rules(self, portfolio: str, rules: list[Rule]) -> None:
        """Per-portfolio limits; existing alert state is kept so a changed limit re-evaluates in place."""
        self.overrides[portfolio] = rules

    @staticmethod
    def metrics(s: RiskSnapshot) -> dict[str, float]:
        m = {"var_pct_nav": s.var["historical"],
             "leverage": s.gross / s.nav if s.nav > 0 else float("inf"),
             "unreliable": 1.0 if s.unreliable else 0.0, "nav_nonpositive": 1.0 if s.nav <= 0 else 0.0}
        for sym, p in s.positions.items():
            m[f"single_name:{sym}"] = abs(p["w"])
        return m

    def _rule(self, key: str, portfolio: str = "") -> Rule | None:
        base = key.split(":")[0]
        return next((r for r in self.overrides.get(portfolio, self.rules) if r.name == base), None)

    def update(self, s: RiskSnapshot) -> list[Alert]:
        events: list[Alert] = []
        for key, val in self.metrics(s).items():
            rule = self._rule(key, s.portfolio)
            if rule is None:
                continue
            st = self.state.setdefault((s.portfolio, key), _State())
            if val > rule.threshold:
                st.breaches, st.clears = st.breaches + 1, 0
            elif val < rule.threshold * (1 - rule.hysteresis):
                st.clears, st.breaches = st.clears + 1, 0
            else:
                st.breaches = 0                   # inside hysteresis band: neither opens nor resolves
                st.clears = 0 if st.alert and st.alert.state != "resolved" else st.clears
            a = st.alert
            if a is None or a.state == "resolved":
                if st.breaches >= rule.debounce_n:
                    st.alert = Alert(str(uuid.uuid4()), s.portfolio, key, rule.severity, "open", val,
                                     rule.threshold, s.computed_at, s.computed_at)
                    events.append(st.alert)
            else:
                st.alert = replace(a, value=val, last_seen=s.computed_at)
                if st.clears >= rule.debounce_n:
                    st.alert = replace(st.alert, state="resolved")
                    events.append(st.alert)
        return events

    def ack(self, alert_id: str) -> Alert | None:
        for st in self.state.values():
            if st.alert and st.alert.alert_id == alert_id and st.alert.state == "open":
                st.alert = replace(st.alert, state="acked")
                return st.alert
        return None

    def active(self) -> list[Alert]:
        return [st.alert for st in self.state.values() if st.alert and st.alert.state != "resolved"]
