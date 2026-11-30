# Data sources

| source | used for | notes |
|---|---|---|
| yfinance | daily bars (equities/ETFs/FX/crypto) | unofficial, delayed, personal/research use only; can break without notice |
| Coinbase candles + WS (public) | crypto bars fallback, live ticks | no key; WS reconnect + REST gap-fill; trade-id dedupe |
| Binance.US WS/REST (public) | live crypto ticks | binance.com blocks some regions; `.US` used |
| FRED | Treasury par curve | free key `FRED_API_KEY`; vintage-aware (`realtime_*`) to avoid look-ahead |
| Kenneth French library | FF3 daily factors | percent → decimal; −99.99 = missing |
| SEC EDGAR | filings list | **requires** `SEC_USER_AGENT="Your Name your@email"` (SEC policy); ≤10 req/s |
| Google News RSS | headlines | no key; Yahoo's RSS endpoint was removed (404) |
| Alpaca market data (IEX) | live US equity/ETF trades | free paper account; **IEX feed only (~2-3% of consolidated volume)**, so prices are real-time but thin. Keys: `ALPACA_KEY_ID`, `ALPACA_SECRET_KEY` |
| Finnhub WebSocket | live US equity trades (alternative) | free key `FINNHUB_API_KEY`; <= 50 symbols, rate limited, no trade ids (synthesized for dedupe) |
| Stooq | (adapter kept, **currently unusable**) | now serves a JavaScript anti-bot challenge; the adapter reports this clearly and the fallback chain skips it. Not circumvented. |

Live mode is crypto by default. For equities run `lab serve ... --source coinbase,alpaca` (or `finnhub`) with the keys in your
environment: equity/ETF symbols then stream live, crypto stays on Coinbase, and FX/indices/options stay priced at last close
(labelled `static`). Outside NYSE hours (weekends, holidays, half-days from the exchange calendar) quiet equity feeds are shown as
**market closed**, not stale. Bad credentials stop that feed with a `auth_failed` status (no retry storm); missing credentials report
`no_credentials` and the rest keeps running. These adapters are tested against local servers speaking the documented protocols; they have
not been run against the live venues from this machine.
