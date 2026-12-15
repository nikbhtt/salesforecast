"""Markdown report for a forecast run."""
from __future__ import annotations

from .data import CleanReport
from .forecast import ForecastResult


def markdown(result: ForecastResult, clean: CleanReport | None = None, title: str = "Sales forecast") -> str:
    d = result.to_dict()
    lines = [f"# {title}", ""]
    if clean is not None:
        lines += [
            f"Input rows: {clean.rows_in}. Same-period rows summed: {clean.duplicates_summed}. "
            f"Empty periods filled with 0: {clean.gaps_filled}.",
            "",
        ]
    imp = d["improvement_vs_baseline_pct"]
    verdict = (
        f"{imp}% lower MAE than {d['baseline_model']}" if imp is not None and imp > 0
        else f"no better than {d['baseline_model']}; treat the forecast with care"
    )
    lines += [f"Chosen model: **{d['chosen_model']}** ({verdict}).", "", "## Backtest", ""]
    lines += ["| Model | MAE | RMSE | MAPE % | MASE | Bias |", "|---|---|---|---|---|---|"]
    for r in d["backtest"]:
        mape = "n/a" if r["mape"] is None else r["mape"]
        lines.append(f"| {r['model']} | {r['mae']} | {r['rmse']} | {mape} | {r['mase']} | {r['bias']} |")
    lines += ["", "MASE below 1 means the model beats the seasonal naive on the training data's own scale.", ""]
    lines += ["## Forecast", "", "| Period | Forecast | Lower | Upper |", "|---|---|---|---|"]
    for r in d["forecast"]:
        lines.append(f"| {r['period']} | {r['forecast']} | {r['lower']} | {r['upper']} |")
    return "\n".join(lines) + "\n"
