"""Real-browser test of the web terminal (headless Chromium via Playwright). Skipped if unavailable."""
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
import uvicorn

from lab.config import Config
from lab.gateway.app import GatewayDeps, create_app
from lab.positions.store import PositionStore

sync_api = pytest.importorskip("playwright.sync_api")
SHOTS = os.environ.get("LAB_SHOT_DIR")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def server():
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], 800), columns=["A", "B"])
    cfg = Config()
    cfg.live.interval, cfg.live.heartbeat_s = 0.1, 0.3
    cfg.slow.interval, cfg.slow.enabled, cfg.live.model_refresh_s = 0.5, True, 0
    cfg.limits.var_pct_nav = 0.001            # force an alert so that panel is exercised
    cfg.pricing.durations = {"B": 8.0}
    store = PositionStore()
    store.seed("p", {"A": 60.0}, 4000.0)
    items = [{"title": "Headline <b>one</b>", "link": "http://example.com/1", "published": 1.0, "source": "t"}]
    deps = GatewayDeps("p", store, rets, pd.Series({"A": 100.0, "B": 100.0}), cfg, "sim", {"A", "B"},
                       executor_factory=lambda: ThreadPoolExecutor(1), news_fn=lambda s: items, market="A",
                       add_symbol_fn=lambda s: (pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 801))), index=range(801)), 50.0))
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(create_app(deps), host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    end = time.time() + 15
    while not srv.started and time.time() < end:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    t.join(5)


@pytest.fixture()
def page(server):
    try:
        pw = sync_api.sync_playwright().start()
        browser = pw.chromium.launch()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no browser: {e}")
    ctx = browser.new_context(viewport={"width": 1280, "height": 1000})
    pg = ctx.new_page()
    errors: list[str] = []
    # the browser logs every non-2xx fetch as a console error; the test sends deliberate 422s
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" and "status of 422" not in m.text else None)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.errors = errors  # type: ignore[attr-defined]
    pg.goto(server)
    yield pg
    ctx.close()
    browser.close()
    pw.stop()


def cmd(pg, text):
    pg.fill("#cmd", text)
    pg.press("#cmd", "Enter")


def test_terminal_end_to_end(page):
    pg = page
    pg.wait_for_function("document.getElementById('status').textContent==='LIVE'", timeout=10000)
    pg.wait_for_function("document.getElementById('nav').textContent.startsWith('$')", timeout=10000)
    assert pg.inner_text("#vh").endswith("%") and pg.inner_text("#lat").endswith("ms")
    pg.wait_for_function("document.querySelectorAll('#pos tbody tr').length>=1")
    # slow path panel populates (Monte Carlo / FHS / EVT)
    pg.wait_for_function("document.getElementById('smv').textContent.endsWith('%')", timeout=30000)
    assert pg.inner_text("#sfv").endswith("%")
    # forced limit breach shows up as an alert row
    pg.wait_for_function("document.querySelector('#alerts tbody').textContent.includes('var_pct_nav')", timeout=15000)

    cmd(pg, "BUY B 5 @ 100")
    pg.wait_for_function("document.getElementById('log').textContent.includes('BUY B 5')")
    pg.wait_for_function("[...document.querySelectorAll('#pos tbody tr')].some(r=>r.cells[0].textContent==='B')", timeout=8000)
    cmd(pg, "BUY ZZZ 1")
    pg.wait_for_function("document.getElementById('log').textContent.includes('UNKNOWN_SYMBOL')")
    cmd(pg, "BUY B 100000")
    pg.wait_for_function("document.getElementById('log').textContent.includes('LEVERAGE_LIMIT')")
    cmd(pg, "FROBNICATE")
    pg.wait_for_function("document.getElementById('log').textContent.includes('unknown command')")

    cmd(pg, "STRESS -20")
    pg.wait_for_function("document.querySelectorAll('#stress tbody tr').length>=1")
    cmd(pg, "CORR")
    pg.wait_for_function("document.querySelectorAll('#corr tr').length>=2")
    cmd(pg, "NEWS A")
    pg.wait_for_function("document.querySelector('#news a')!==null")
    link = pg.query_selector("#news a")
    assert link.inner_text() == "Headline <b>one</b>"          # rendered as text, never as HTML (XSS-safe)
    assert pg.query_selector("#news b") is None and link.get_attribute("rel") == "noopener noreferrer"

    cmd(pg, "CHART A")
    pg.wait_for_function("document.getElementById('ctitle').textContent.includes('CHART A')", timeout=15000)
    pg.wait_for_function("(()=>{const c=document.getElementById('chart');const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;for(let i=3;i<d.length;i+=4)if(d[i])return true;return false})()", timeout=15000)

    cmd(pg, "ACK 1")
    pg.wait_for_function("document.getElementById('log').textContent.includes('acked')", timeout=8000)
    assert pg.errors == [], pg.errors
    if SHOTS:
        pg.screenshot(path=os.path.join(SHOTS, "terminal-desktop.png"), full_page=True)


def test_mobile_layout_has_no_horizontal_scroll(server, page):
    pg = page
    pg.set_viewport_size({"width": 390, "height": 800})
    pg.wait_for_function("document.getElementById('nav').textContent.startsWith('$')", timeout=10000)
    over = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    assert over <= 1, f"page scrolls horizontally by {over}px on a phone"
    if SHOTS:
        pg.screenshot(path=os.path.join(SHOTS, "terminal-mobile.png"), full_page=True)


def test_disconnect_banner_and_reconnect(server, page):
    pg = page
    pg.wait_for_function("document.getElementById('status').textContent==='LIVE'", timeout=10000)
    pg.evaluate("ws.close()")
    pg.wait_for_function("document.getElementById('status').textContent==='RECONNECTING'")
    pg.wait_for_function("document.getElementById('status').textContent==='LIVE'", timeout=10000)


def test_options_greeks_and_extended_commands(page):
    pg = page
    pg.wait_for_function("document.getElementById('status').textContent==='LIVE'", timeout=10000)
    cmd(pg, "BUY A|2027-06-18|C|100 1")
    pg.wait_for_function("document.getElementById('log').textContent.includes('BUY A|2027-06-18|C|100')", timeout=8000)
    pg.wait_for_function("(()=>{const t=document.getElementById('gd').textContent;return t!=='-'&&t!=='0'})()", timeout=10000)
    assert "A|2027-06-18|C|100" in pg.inner_text("#pos")
    pg.wait_for_function("document.getElementById('gv').textContent.replace(/[,.]/g,'')!=='-'", timeout=5000)
    cmd(pg, "STRESS VOL 5")
    pg.wait_for_function("document.querySelector('#stress tbody').textContent.includes('vol +5%')", timeout=8000)
    cmd(pg, "STRESS RATES 100")
    pg.wait_for_function("document.querySelector('#stress tbody').textContent.includes('rates +100bp')", timeout=8000)
    cmd(pg, "DV01")
    pg.wait_for_function("document.getElementById('log').textContent.includes('DV01') || document.getElementById('log').textContent.includes('no rate-sensitive')", timeout=8000)
    cmd(pg, "IV A|2027-06-18|C|100 45")
    pg.wait_for_function("document.getElementById('log').textContent.includes('IV A|2027-06-18|C|100 = 45%')", timeout=8000)
    pg.wait_for_function("[...document.querySelectorAll('#pos tbody tr')].some(r=>r.textContent.includes('45.00% *'))", timeout=10000)
    cmd(pg, "LIMIT VAR 9")
    pg.wait_for_function("document.getElementById('log').textContent.includes('limit VAR = 9')", timeout=8000)
    cmd(pg, "LIMITS")
    pg.wait_for_function("document.getElementById('log').textContent.includes('VaR 9.00%')", timeout=8000)
    cmd(pg, "LIMIT VAR CLEAR")
    pg.wait_for_function("document.getElementById('log').textContent.includes('reset to default')", timeout=8000)
    cmd(pg, "ADD C")
    pg.wait_for_function("document.getElementById('log').textContent.includes('added C')", timeout=15000)
    cmd(pg, "BUY C|2027-06-18|C|100 1 @ 5")
    pg.wait_for_function("document.getElementById('log').textContent.includes('BUY C|2027-06-18')", timeout=8000)
    assert pg.errors == [], pg.errors


@pytest.fixture(scope="module")
def multi_server():
    import httpx
    rng = np.random.default_rng(1)
    rets = pd.DataFrame(rng.multivariate_normal([0, 0], [[1e-4, 3e-5], [3e-5, 4e-4]], 800), columns=["A", "B"])
    cfg = Config()
    cfg.live.interval, cfg.live.heartbeat_s, cfg.live.model_refresh_s = 0.1, 0.3, 0
    cfg.slow.interval, cfg.slow.enabled = 0.5, True
    store = PositionStore()
    store.seed("growth", {"A": 60.0}, 4000.0)
    store.seed("income", {"B": 30.0}, 1000.0)
    deps = GatewayDeps("growth", store, rets, pd.Series({"A": 100.0, "B": 100.0}), cfg, "sim", {"A", "B"},
                       executor_factory=lambda: ThreadPoolExecutor(2), extra_names=["income"], market="A")
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(create_app(deps), host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    end = time.time() + 15
    while not srv.started and time.time() < end:
        time.sleep(0.05)
    base = f"http://127.0.0.1:{port}"
    yield base, httpx.Client(base_url=base)
    srv.should_exit = True
    t.join(5)


def test_multi_portfolio_overview_switching_and_creation(multi_server):
    base, api = multi_server
    try:
        pw = sync_api.sync_playwright().start()
        browser = pw.chromium.launch()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no browser: {e}")
    pg = browser.new_context(viewport={"width": 1280, "height": 1000}).new_page()
    errors: list[str] = []
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" and "status of 4" not in m.text and "status of 503" not in m.text else None)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(base)
    pg.wait_for_function("document.querySelectorAll('#pfs tbody tr').length>=3", timeout=15000)
    rows = pg.inner_text("#pfs tbody")
    assert "growth" in rows and "income" in rows and "ALL (aggregate)" in rows
    pg.wait_for_function("document.getElementById('viewing').textContent.includes('growth')")
    pg.wait_for_function("[...document.querySelectorAll('#pos tbody tr')].some(r=>r.cells[0].textContent==='A')", timeout=10000)

    pg.click("#pfs tbody tr:has-text('income')")                     # click to switch
    pg.wait_for_function("document.getElementById('viewing').textContent.includes('income')")
    pg.wait_for_function("[...document.querySelectorAll('#pos tbody tr')].map(r=>r.cells[0].textContent).join()==='B'", timeout=10000)
    pg.wait_for_function("document.getElementById('smv').textContent.endsWith('%')", timeout=30000)   # slow path for income

    cmd(pg, "BUY A 2 @ 100")                                          # goes to the selected portfolio only
    pg.wait_for_function("document.getElementById('log').textContent.includes('[income] BUY A')", timeout=8000)
    assert api.get("/api/state", params={"portfolio": "income"}).json()["qty"] == {"B": 30.0, "A": 2.0}
    assert api.get("/api/state", params={"portfolio": "growth"}).json()["qty"] == {"A": 60.0}

    cmd(pg, "PF ALL")
    pg.wait_for_function("document.getElementById('viewing').textContent.includes('read-only')")
    cmd(pg, "BUY A 1")
    pg.wait_for_function("document.getElementById('log').textContent.includes('READ_ONLY')", timeout=8000)

    cmd(pg, "NEWPF retire 7000")
    pg.wait_for_function("document.getElementById('viewing').textContent.includes('retire')", timeout=10000)
    pg.wait_for_function("document.querySelectorAll('#pfs tbody tr').length>=4", timeout=10000)
    pg.wait_for_function("document.getElementById('nav').textContent.includes('7,000')", timeout=10000)
    cmd(pg, "PF nope")
    pg.wait_for_function("document.getElementById('log').textContent.includes('unknown portfolio')")
    assert errors == [], errors
    if SHOTS:
        pg.screenshot(path=os.path.join(SHOTS, "terminal-multi.png"), full_page=False)
    pg.context.browser.close()
    pw.stop()
