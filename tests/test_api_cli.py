import json

import pytest
from fastapi.testclient import TestClient

from salesforecast.api import app
from salesforecast.cli import main
from salesforecast.data import synthetic_sales

client = TestClient(app)


def _points(periods=120, seed=2):
    df = synthetic_sales(periods=periods, seed=seed)
    return [{"date": d, "value": float(v)} for d, v in zip(df.date, df.qty)]


def test_api_returns_backtest_and_forecast():
    r = client.post("/forecast", json={"points": _points(), "freq": "W", "horizon": 4, "folds": 2})
    assert r.status_code == 200
    body = r.json()
    assert len(body["forecast"]) == 4
    assert body["chosen_model"] == body["backtest"][0]["model"]
    assert body["input"]["periods"] == 120


def test_api_rejects_bad_payloads():
    pts = _points(10)
    pts[3]["value"] = -5
    assert client.post("/forecast", json={"points": pts}).status_code == 422
    assert client.post("/forecast", json={"points": _points(6), "horizon": 8, "folds": 3}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"


def test_cli_demo_backtest_and_forecast(tmp_path, capsys):
    csv = tmp_path / "s.csv"
    assert main(["demo", "--out", str(csv)]) == 0
    assert main(["backtest", str(csv), "--json", "--horizon", "6"]) == 0
    rows = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert rows[0]["mase"] < 1
    md = tmp_path / "f.md"
    assert main(["forecast", str(csv), "--horizon", "6", "--out", str(md)]) == 0
    text = md.read_text()
    assert "Chosen model" in text and text.count("| 20") >= 6


def test_cli_quality_gate_and_errors(tmp_path):
    csv = tmp_path / "s.csv"
    main(["demo", "--out", str(csv)])
    assert main(["backtest", str(csv), "--max-mase", "0.01"]) == 1
    assert main(["backtest", str(tmp_path / "missing.csv")]) == 2


def test_cli_forecasts_each_sku_separately(tmp_path, capsys):
    a = synthetic_sales(periods=110, seed=1).assign(sku="A")
    b = synthetic_sales(periods=110, seed=2, level=50, season_amp=5).assign(sku="B")
    c = synthetic_sales(periods=5, seed=3).assign(sku="C")  # too short: reported, not fatal
    csv = tmp_path / "multi.csv"
    import pandas as pd

    pd.concat([a, b, c]).to_csv(csv, index=False)
    out = tmp_path / "multi.json"
    assert main(["forecast", str(csv), "--by", "sku", "--horizon", "4", "--folds", "2", "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert set(data) == {"A", "B", "C"}
    assert len(data["A"]["forecast"]) == 4 and "error" in data["C"]
