# salesforecast

Sales forecasts you can defend. `salesforecast` turns a raw sales log into a
regular weekly, daily or monthly series. It then backtests several models on
the history and keeps the one that actually beats a seasonal-naive baseline.
You get a forecast with prediction intervals, plus a table showing how every
model did.

It runs as a CLI, a Python library or a FastAPI endpoint.

## The problem

Small retailers, D2C brands and distributors often forecast in a spreadsheet
with a moving average or "same week last year". Nobody checks whether that
method is any good. When someone does try a fancier model, it is usually judged
on the same data it was fitted to, so it always looks great. Then it misses
badly on next month's order.

`salesforecast` does the boring, important part:

- It cleans the log. Rows in the same period are summed, empty periods count as
  zero sales, and returns are not silently mixed in.
- It runs a **rolling-origin backtest**. The tool trains on the past, forecasts
  the next window and moves forward, so no model ever sees the data it is
  scored on.
- It compares the models against simple baselines on MAE, RMSE, MAPE, MASE and
  bias, then picks the winner.
- It says plainly when nothing beats the baseline.

## Quick start

```bash
pip install -e ".[dev]"

salesforecast demo --out demo_sales.csv            # 3 years of synthetic weekly sales
salesforecast backtest demo_sales.csv --horizon 8  # compare models
salesforecast forecast demo_sales.csv --horizon 8 --out report.md
```

Backtest on the demo data (3 folds of 8 weeks):

```
           model   mae  rmse  mape  mase   bias
    ets_seasonal  6.93  8.59  2.43 0.164  -2.30
       ets_trend 14.22 16.93  4.97 0.337  -6.66
           naive 15.96 19.60  5.52 0.379  -1.54
moving_average_4 16.52 19.92  5.71 0.393  -1.12
  seasonal_naive 41.38 42.44 14.42 0.982 -41.38
```

The full report is in [examples/forecast_report.md](examples/forecast_report.md).
The demo data is synthetic (trend, yearly seasonality and noise, seeded), so
these numbers show how the tool works. They are not a claim about real-world
accuracy.

### Several products at once

```bash
salesforecast forecast orders.csv --by sku --horizon 4 --format json --out forecast.json
```

Each SKU is cleaned, backtested and forecast on its own. A SKU with too little
history gets an `error` entry instead of failing the whole run.

### As a CI or pipeline gate

```bash
salesforecast backtest sales.csv --max-mase 0.8   # exit 1 if the best model is not good enough
```

Exit codes: `0` ok, `1` the quality gate failed, `2` bad input.

### As an API

```bash
pip install -e ".[serve]"
uvicorn salesforecast.api:app
```

```http
POST /forecast
{"points": [{"date": "2024-01-01", "value": 120}, ...], "freq": "W", "horizon": 8, "folds": 3}
```

The response contains `chosen_model`, `baseline_model`,
`improvement_vs_baseline_pct`, the `backtest` table, the `forecast` points with
`lower` and `upper` bounds, and a summary of the input cleaning. Bad input
returns 422 with a readable message.

## Models

| Name | What it does |
|---|---|
| `naive` | repeats the last value |
| `seasonal_naive` | repeats the value from one season ago (the baseline) |
| `moving_average_4` | flat at the mean of the last 4 periods |
| `ets_trend` | Holt's damped additive trend (statsmodels) |
| `ets_seasonal` | Holt-Winters with damped trend and additive seasonality |

A model is only tried when the training window is long enough for it. For
example, seasonal ETS needs at least two full seasons. Season length defaults
to 7 for daily data, 52 for weekly and 12 for monthly; override it with
`--season`.

## Design choices

- **Baselines first.** Every result is reported against seasonal naive, which
  is the method most teams already use. MASE puts each fold's error on the scale
  of that baseline, so a value below 1 means the model is doing better.
- **No look-ahead.** Each fold builds a fresh model from a factory and fits it
  only on data before the test window. A test checks this with a spy model.
- **Gaps are zero, negatives are an error.** In an order log, a week with no
  rows had no sales. Returns usually need separate handling, so they are
  rejected unless `--allow-negative` is passed.
- **Simple, honest intervals.** Bounds come from the in-sample one-step
  residual spread, widened by the square root of the horizon and clipped at
  zero. They are an approximation and are documented as one.
- **Small surface.** The only dependencies are numpy, pandas, statsmodels and
  FastAPI. There is no deep-learning stack to babysit.

## Tests

```bash
pytest -q
```

There are 24 test cases covering cleaning and gap filling, each model, metric
values, fold placement, no-leakage, model selection on seasonal data, interval
shape, the API, CLI exit codes and multi-SKU runs. CI runs them on Python 3.10
and 3.12, then runs the backtest gate on the demo data.

## Limits

- One series at a time per model. There is no hierarchical reconciliation
  across SKUs or stores.
- It has no holiday or promotion regressors. If those drive your sales, this is
  a baseline to beat, not the final model.
- The intervals are approximate (see above).

## License

MIT
