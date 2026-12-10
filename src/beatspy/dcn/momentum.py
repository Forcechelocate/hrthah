"""The Momentum model: classical momentum strategies, ranked and combined.

This is not an LLM decision model. At each decision it computes seven momentum
signals from the frozen prices the harness already holds, turns each into a rank
among the names asked about, and maps the mean rank to a probability with the TPI
baseline's mapping. Nothing is fitted.

Signals, with what the frozen snapshots force:
  mom-01  cross-sectional momentum: the 12-1 return (the Fama-French UMD window)
  mom-02  time-series momentum: the 12-month return in excess of SPY's own
  mom-03  52-week high: distance below the high of the last 252 closes
  mom-04  risk-managed momentum: the 12-1 return over the stock's own volatility
  mom-05  industry momentum: the mean 6-1 return of the other names in the sector
  mom-06  residual momentum: the published 126-day beta version in `stock_signals`,
          because the snapshots hold 13 to 19 months of prices and the paper needs
          about three years
  mom-07  200-day moving average: distance from the mean of the last 200 closes
Earnings momentum is left out: the snapshots carry prices only.

Every read goes through `DataService.window`, so no bar dated after the decision
can enter an answer. A name keeps the average of the signals it has. It is
reported as missing coverage only when every selected signal is missing or it has
no close on the decision day, never as a fabricated neutral.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from datetime import date

import numpy as np
import pandas as pd

from ..data.service import DataService
from ..schemas import ChoiceAnswer, NoulAnswer, Question, ScoreAnswer
from .clients import DcnResult
from .state import SECTORS
from .stock_signals import StockSignalClient
from .tpi import probability

SIGNALS = ("mom-01", "mom-02", "mom-03", "mom-04", "mom-05", "mom-06", "mom-07")
LONG_BARS = 253  # twelve months of sessions, the longest lookback
MA_BARS = 200
PEER_BARS = 127  # six months of returns plus the base close a month back


def price_signals(close: pd.Series, market: pd.Series) -> dict[str, float]:
    """mom-01, 02, 03, 04 and 07 at the last close. A short history leaves NaN."""
    values = close.to_numpy(dtype=float)
    benchmark = market.to_numpy(dtype=float)
    out: dict[str, float] = dict.fromkeys(("mom-01", "mom-02", "mom-03", "mom-04", "mom-07"), math.nan)
    if len(values) >= LONG_BARS and (values[-LONG_BARS:] > 0).all():
        ret_12_1 = values[-22] / values[-253] - 1.0
        if len(benchmark) >= LONG_BARS and (benchmark[-LONG_BARS:] > 0).all():
            out["mom-02"] = (values[-1] / values[-253] - 1.0) - (benchmark[-1] / benchmark[-253] - 1.0)
        out["mom-01"] = ret_12_1
        out["mom-03"] = values[-1] / values[-252:].max() - 1.0
        volatility = np.diff(np.log(values[-253:])).std() * math.sqrt(252.0)
        if volatility > 0.0:
            out["mom-04"] = ret_12_1 / volatility
    if len(values) >= MA_BARS and (values[-MA_BARS:] > 0).all():
        out["mom-07"] = values[-1] / values[-MA_BARS:].mean() - 1.0
    return out


def return_6_1(close: pd.Series) -> float:
    """The 6-1 return at the last close, NaN before six months plus a skip month of history."""
    values = close.to_numpy(dtype=float)
    if len(values) < PEER_BARS or not (values[-PEER_BARS:] > 0).all():
        return math.nan
    return values[-22] / values[-127] - 1.0


def peer_momentum(returns_6_1: dict[str, float], sector_of: Callable[[str], str | None]) -> dict[str, float]:
    """mom-05: the mean 6-1 return of the other names in the same sector; NaN without a peer."""
    out: dict[str, float] = {}
    for ticker in returns_6_1:
        sector = sector_of(ticker)
        others = [
            value
            for name, value in returns_6_1.items()
            if name != ticker and sector is not None and sector_of(name) == sector and not math.isnan(value)
        ]
        out[ticker] = sum(others) / len(others) if others else math.nan
    return out


def composite(table: pd.DataFrame) -> pd.Series:
    """The mean of the midpoint ranks in each row; NaN where every signal is NaN.

    A midpoint rank is (rank - 0.5) / count, so the middle name sits at 0.5 and a
    single name does not jump to the top of its column.
    """
    counts = table.notna().sum().to_numpy(dtype=float)
    ranks = table.rank(axis=0).to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        midpoints = pd.DataFrame((ranks - 0.5) / counts, index=table.index, columns=table.columns)
    return midpoints.mean(axis=1)


class MomentumClient(StockSignalClient):
    """The combined momentum model, or any subset of its signals, on the frozen data."""

    def __init__(self, data: DataService, signals: Sequence[str] = SIGNALS):
        super().__init__(data, "momentum")
        if unknown := set(signals) - set(SIGNALS):
            raise ValueError(f"unknown momentum signal(s): {', '.join(sorted(unknown))}")
        self.signals = tuple(signals)

    async def decide(self, state: dict, questions: dict[str, Question]) -> DcnResult:
        started = time.perf_counter()
        day = date.fromisoformat(state["as_of"])
        market = self.data.window(self.data.benchmark, day, LONG_BARS)
        market_close = market["close"] if market is not None else pd.Series(dtype=float)
        rows: dict[str, dict[str, float]] = {}
        returns_6_1: dict[str, float] = {}
        for question in questions.values():
            ticker = question.instructions["ticker"]
            if ticker in rows:
                continue
            frame = self.data.window(ticker, day, LONG_BARS)
            # No close on the decision day is missing coverage, never a stale answer.
            if frame is None or frame.index[-1].date() != day:
                continue
            close = frame["close"]
            rows[ticker] = price_signals(close, market_close)
            rows[ticker]["mom-06"] = self._signals(day, ticker)[0]
            returns_6_1[ticker] = return_6_1(close)
        for ticker, value in peer_momentum(returns_6_1, SECTORS.get).items():
            rows[ticker]["mom-05"] = value
        table = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=self.signals)
        probabilities = {
            ticker: probability(100.0 * score)
            for ticker, score in composite(table).items()
            if not math.isnan(score)
        }

        answers: dict[str, object] = {}
        missing: list[str] = []
        for question_id, question in questions.items():
            p = probabilities.get(question.instructions["ticker"])
            if p is None:
                missing.append(question_id)
            elif question.type == "noul":
                answers[question_id] = NoulAnswer(noul=p)
            elif question.type == "choice":
                answers[question_id] = ChoiceAnswer(
                    choice="outperform" if p >= 0.5 else "underperform",
                    probabilities={"outperform": p, "underperform": 1.0 - p},
                )
            else:
                levels = question.criteria or []
                answers[question_id] = ScoreAnswer(
                    score=p * (len(levels) - 1),
                    legend={str(i): str(level) for i, level in enumerate(levels)},
                )
        return DcnResult(
            answers=answers, missing_ids=missing, latency_s=time.perf_counter() - started, requests=0
        )
