# Sales forecast

Input rows: 156. Same-period rows summed: 0. Empty periods filled with 0: 0.

Chosen model: **ets_seasonal** (83.2% lower MAE than seasonal_naive).

## Backtest

| Model | MAE | RMSE | MAPE % | MASE | Bias |
|---|---|---|---|---|---|
| ets_seasonal | 6.93 | 8.59 | 2.43 | 0.164 | -2.3 |
| ets_trend | 14.22 | 16.93 | 4.97 | 0.337 | -6.66 |
| naive | 15.96 | 19.6 | 5.52 | 0.379 | -1.54 |
| moving_average_4 | 16.52 | 19.92 | 5.71 | 0.393 | -1.12 |
| seasonal_naive | 41.38 | 42.44 | 14.42 | 0.982 | -41.38 |

MASE below 1 means the model beats the seasonal naive on the training data's own scale.

## Forecast

| Period | Forecast | Lower | Upper |
|---|---|---|---|
| 2025-12-29 | 321.95 | 312.54 | 331.36 |
| 2026-01-05 | 330.11 | 316.8 | 343.41 |
| 2026-01-12 | 333.96 | 317.67 | 350.26 |
| 2026-01-19 | 340.87 | 322.05 | 359.68 |
| 2026-01-26 | 343.32 | 322.29 | 364.36 |
| 2026-02-02 | 348.55 | 325.5 | 371.59 |
| 2026-02-09 | 360.06 | 335.17 | 384.95 |
| 2026-02-16 | 361.47 | 334.86 | 388.08 |
