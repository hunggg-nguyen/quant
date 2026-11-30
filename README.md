# RiskLab

Real-time portfolio risk engine with a web terminal — VaR, options pricing, stress tests, and live market data.

```bash
make demo                                        # two portfolios on a simulated feed → http://127.0.0.1:8765
make test                                        # run all tests
make native                                      # build the C++ extension (requires cmake, ninja)

lab var configs/portfolios/sample.yaml           # VaR / ES report
lab backtest configs/portfolios/sample.yaml      # rolling VaR backtest
lab stress configs/portfolios/sample.yaml        # historical stress scenarios
lab chain AAPL                                   # live options chain + implied vols
lab surface AAPL                                 # implied vol surface
lab greeks                                       # Black-Scholes Greeks
lab serve configs/portfolios/crypto.yaml         # live feed (Coinbase)
lab serve configs/portfolios/sample.yaml --source sim   # simulated feed, no network needed
```

> Educational use only — not investment advice. Data is free, delayed, and unofficial.
