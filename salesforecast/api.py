"""FastAPI service: POST a series, get a backtested forecast back."""
from __future__ import annotations

from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .data import DataError, season_length, to_series
from .forecast import auto_forecast

app = FastAPI(title="salesforecast", version=__version__)


class Point(BaseModel):
    date: str
    value: float


class ForecastRequest(BaseModel):
    points: list[Point] = Field(min_length=3)
    freq: Literal["D", "W", "M"] = "W"
    horizon: int = Field(default=8, ge=1, le=104)
    folds: int = Field(default=3, ge=1, le=10)
    season: int | None = Field(default=None, ge=2, le=366)
    allow_negative: bool = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/forecast")
def forecast(req: ForecastRequest) -> dict:
    df = pd.DataFrame([p.model_dump() for p in req.points])
    try:
        series, clean = to_series(df, "date", "value", req.freq, req.allow_negative)
        m = req.season or season_length(req.freq)
        result = auto_forecast(series, req.freq, req.horizon, m, req.folds)
    except (DataError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    body = result.to_dict()
    body["input"] = {
        "periods": int(len(series)),
        "gaps_filled": clean.gaps_filled,
        "duplicates_summed": clean.duplicates_summed,
    }
    return body
