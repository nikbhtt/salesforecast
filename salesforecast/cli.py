"""Command line: demo data, backtest and forecast."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .backtest import compare
from .data import DataError, season_length, split_by, synthetic_sales, to_series
from .forecast import auto_forecast, forecast_many
from .report import markdown


def _load(args):
    df = pd.read_csv(args.csv)
    m = args.season or season_length(args.freq)
    return df, m


def _cmd_demo(args) -> int:
    df = synthetic_sales(periods=args.periods, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} rows to {args.out}")
    return 0


def _cmd_backtest(args) -> int:
    df, m = _load(args)
    s, _ = to_series(df, args.date_col, args.value_col, args.freq, args.allow_negative)
    scores = compare(s.to_numpy(dtype=float), args.horizon, args.folds, m)
    rows = [sc.row() for sc in scores]
    print(json.dumps(rows, indent=2) if args.json else pd.DataFrame(rows).to_string(index=False))
    if args.max_mase is not None and scores[0].mase > args.max_mase:
        print(f"best MASE {scores[0].mase:.3f} is above --max-mase {args.max_mase}", file=sys.stderr)
        return 1
    return 0


def _cmd_forecast(args) -> int:
    df, m = _load(args)
    if args.by:
        groups = {}
        for key, g in split_by(df, args.by).items():
            groups[key], _ = to_series(g, args.date_col, args.value_col, args.freq, args.allow_negative)
        out = forecast_many(groups, args.freq, args.horizon, m, args.folds)
        text = json.dumps(out, indent=2)
    else:
        s, clean = to_series(df, args.date_col, args.value_col, args.freq, args.allow_negative)
        res = auto_forecast(s, args.freq, args.horizon, m, args.folds)
        text = json.dumps(res.to_dict(), indent=2) if args.format == "json" else markdown(res, clean)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="salesforecast", description="Backtested sales forecasts")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="write a synthetic weekly sales CSV")
    d.add_argument("--out", default="demo_sales.csv")
    d.add_argument("--periods", type=int, default=156)
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(func=_cmd_demo)

    for name, func in (("backtest", _cmd_backtest), ("forecast", _cmd_forecast)):
        c = sub.add_parser(name)
        c.add_argument("csv")
        c.add_argument("--freq", choices=["D", "W", "M"], default="W")
        c.add_argument("--horizon", type=int, default=8)
        c.add_argument("--folds", type=int, default=3)
        c.add_argument("--season", type=int, default=None)
        c.add_argument("--date-col", default="date")
        c.add_argument("--value-col", default="qty")
        c.add_argument("--allow-negative", action="store_true")
        c.set_defaults(func=func)
    bt = sub.choices["backtest"]
    bt.add_argument("--json", action="store_true")
    bt.add_argument("--max-mase", type=float, default=None, help="exit 1 if the best model is worse")
    fc = sub.choices["forecast"]
    fc.add_argument("--by", default=None, help="column to forecast separately, e.g. sku")
    fc.add_argument("--format", choices=["md", "json"], default="md")
    fc.add_argument("--out", default=None)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (DataError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
