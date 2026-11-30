"""Generate a self-contained Chart.js breach-timeline HTML report from backtest results."""
from __future__ import annotations

import json

from lab.risk.backtest import BacktestResult

_METHOD_COLORS: dict[str, str] = {
    "historical":  "#60a5fa",
    "parametric":  "#fb923c",
    "monte_carlo": "#a78bfa",
    "fhs":         "#34d399",
    "evt":         "#f472b6",
}


def render_html(results: dict[str, BacktestResult], name: str, conf: float) -> str:
    """Return a self-contained HTML page with a Chart.js breach timeline."""
    first = next(iter(results.values()))
    dates = [str(d)[:10] for d in first.series.index]
    rets_pct = (first.series["ret"] * 100).round(4).tolist()

    var_lines: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for mname, bt in results.items():
        color = _METHOD_COLORS.get(mname, "#94a3b8")
        var_aligned = bt.series["var"].reindex(first.series.index).ffill().fillna(0.0)
        var_pct = (var_aligned * 100).round(4).tolist()
        var_lines.append({"label": mname, "data": var_pct, "color": color})
        summary_rows.append({
            "method": mname,
            "n": bt.n,
            "exceptions": bt.exceptions,
            "expected": round(bt.expected, 1),
            "breach_rate": f"{bt.exceptions / bt.n:.2%}" if bt.n else "—",
            "kupiec_p": f"{bt.kupiec.p_value:.3f}",
            "zone": bt.zone,
            "color": color,
        })

    data_json = json.dumps({"dates": dates, "rets": rets_pct, "var_lines": var_lines,
                            "summary": summary_rows, "conf": conf, "name": name})

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VaR Backtest — {name}</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #0a0a0f; --surface: #12121a; --border: #1e1e2e;
    --text: #e2e8f0; --dim: #64748b; --amber: #fbbf24;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--text); font-family: 'JetBrains Mono', 'Fira Code', monospace; font-size: 13px; padding: 20px; }}
  h1 {{ color: var(--amber); font-size: 15px; margin-bottom: 4px; letter-spacing: 0.05em; }}
  .sub {{ color: var(--dim); font-size: 11px; margin-bottom: 20px; }}
  .chart-wrap {{ background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 16px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--surface); border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }}
  th {{ background: #1a1a2e; color: var(--dim); padding: 8px 12px; text-align: left; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; border-bottom: 1px solid var(--border); }}
  td {{ padding: 8px 12px; border-bottom: 1px solid var(--border); }}
  tr:last-child td {{ border-bottom: none; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 3px; font-size: 10px; font-weight: 700; text-transform: uppercase; }}
  .green {{ background: #14532d; color: #4ade80; }}
  .yellow {{ background: #713f12; color: #fbbf24; }}
  .red {{ background: #7f1d1d; color: #f87171; }}
  @media(prefers-color-scheme: light) {{
    :root {{ --bg: #f8fafc; --surface: #fff; --border: #e2e8f0; --text: #1e293b; --dim: #64748b; }}
  }}
</style>
</head>
<body>
<h1>VaR Backtest — {name}</h1>
<div class="sub">Confidence: {conf:.0%} &nbsp;|&nbsp; Constant-weight pseudo-portfolio &nbsp;|&nbsp; p&lt;0.05 = rejected</div>
<div class="chart-wrap"><canvas id="chart"></canvas></div>
<table id="summary"></table>
<script>
const D = {data_json};
const ctx = document.getElementById('chart').getContext('2d');

const barColors = D.rets.map(r => r >= 0 ? 'rgba(74,222,128,0.6)' : 'rgba(248,113,113,0.6)');

const datasets = [
  {{
    type: 'bar', label: 'Daily Return (%)', data: D.rets,
    backgroundColor: barColors, borderWidth: 0, yAxisID: 'y', order: 10,
  }},
  ...D.var_lines.map(v => ({{
    type: 'line', label: v.label + ' VaR (%)', data: v.data,
    borderColor: v.color, borderWidth: 2, borderDash: [4,3],
    pointRadius: 0, fill: false, yAxisID: 'y', order: 1,
  }})),
];

new Chart(ctx, {{
  data: {{ labels: D.dates, datasets }},
  options: {{
    responsive: true, interaction: {{ mode: 'index', intersect: false }},
    plugins: {{
      legend: {{ labels: {{ color: '#94a3b8', font: {{ size: 11 }} }} }},
      tooltip: {{ backgroundColor: '#1e1e2e', titleColor: '#e2e8f0', bodyColor: '#94a3b8' }},
    }},
    scales: {{
      x: {{ ticks: {{ color: '#475569', maxTicksLimit: 12, maxRotation: 0 }}, grid: {{ color: '#1e1e2e' }} }},
      y: {{ ticks: {{ color: '#475569', callback: v => v.toFixed(1) + '%' }}, grid: {{ color: '#1e1e2e' }} }},
    }},
  }},
}});

const tbody = document.getElementById('summary');
const headers = ['Method','Forecasts','Exceptions','Expected','Breach Rate','Kupiec p','Zone'];
tbody.innerHTML = '<tr>' + headers.map(h => `<th>${{h}}</th>`).join('') + '</tr>' +
  D.summary.map(r => `<tr>
    <td><span class="dot" style="background:${{r.color}}"></span>${{r.method}}</td>
    <td>${{r.n}}</td><td>${{r.exceptions}}</td><td>${{r.expected}}</td>
    <td>${{r.breach_rate}}</td><td>${{r.kupiec_p}}</td>
    <td><span class="badge ${{r.zone}}">${{r.zone}}</span></td>
  </tr>`).join('');
</script>
</body>
</html>"""
