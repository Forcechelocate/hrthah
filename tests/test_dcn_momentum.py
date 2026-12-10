"""The Momentum model: seven classical momentum signals, ranked and combined.

Checked against hand-computed values on a fixed series, against the residual
momentum BeatSPY already publishes, and through offline runs of the real harness.
No network and no credentials.
"""

from __future__ import annotations

import asyncio
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

import conftest
from beatspy.config import DecisionConfig, Settings
from beatspy.data.service import DataService
from beatspy.dcn import momentum, tpi
from beatspy.dcn.clients import make_client
from beatspy.dcn.questions import build_questions
from beatspy.dcn.runner import read_run
from beatspy.dcn.stock_signals import StockSignalClient
from conftest import run_offline


def _bars(close: pd.Series, ticker: str) -> pd.DataFrame:
    """A prices frame for `DataService` whose every OHLC field equals the close."""
    values = close.to_numpy(dtype=float)
    return pd.DataFrame({
        "date": close.index, "ticker": ticker, "open": values, "high": values, "low": values,
        "close": values, "volume": 1_000_000.0,
    })


def _linear_closes(bars: int = 253) -> pd.Series:
    """The close rises one point a session from 100, so every 12-month quantity is arithmetic."""
    return pd.Series(100.0 + np.arange(bars), index=pd.bdate_range("2020-01-02", periods=bars))


def _service(*tickers: str, close: pd.Series | None = None) -> tuple[DataService, date]:
    close = _linear_closes() if close is None else close
    prices = pd.concat([_bars(close, ticker) for ticker in (*tickers, "SPY")], ignore_index=True)
    return DataService(prices, benchmark="SPY"), close.index[-1].date()


def _expected(position: int, count: int) -> float:
    """The probability the client must give the name at `position` counting from the weakest."""
    return tpi.probability(100.0 * (position - 0.5) / count)


@pytest.fixture
def long_history(monkeypatch):
    """Stretch the synthetic prices back to 2020 so the 12-month signals have history."""
    original = conftest.make_prices
    monkeypatch.setattr(
        conftest, "make_prices", lambda tickers=None, **options: original(tickers, start="2020-01-02", **options)
    )


def test_price_signals_match_hand_computed_values():
    close = _linear_closes()
    market = pd.Series(200.0 + np.arange(253), index=close.index)
    signals = momentum.price_signals(close, market)

    assert signals["mom-01"] == pytest.approx(331.0 / 100.0 - 1.0)
    assert signals["mom-02"] == pytest.approx((352.0 / 100.0 - 1.0) - (452.0 / 200.0 - 1.0))
    assert signals["mom-03"] == pytest.approx(0.0)  # a rising series closes at its 52-week high
    assert signals["mom-07"] == pytest.approx(352.0 / 252.5 - 1.0)

    # Sessions alternate between +1% and -1%, so the 231 returns inside the 12-1 window
    # add up to +1% and the 252 daily log returns have a standard deviation of exactly 1%.
    steps = np.where(np.arange(1, 253) % 2 == 1, 0.01, -0.01)
    zigzag = pd.Series(100.0 * np.exp(np.cumsum(np.r_[0.0, steps])), index=close.index)
    flat_market = pd.Series(100.0, index=close.index)
    zig = momentum.price_signals(zigzag, flat_market)
    assert zig["mom-01"] == pytest.approx(np.expm1(0.01))
    assert zig["mom-04"] == pytest.approx(np.expm1(0.01) / (0.01 * np.sqrt(252.0)))
    assert zig["mom-02"] == pytest.approx(0.0)
    assert zig["mom-03"] == pytest.approx(math.exp(-0.01) - 1.0)
    assert zig["mom-07"] == pytest.approx(100.0 / (50.0 * (math.exp(0.01) + 1.0)) - 1.0)

    # The three quantities BeatSPY already computes for the LLM state agree with this module.
    service, day = _service("TEST", close=close)
    indicators = service.indicators("TEST", day)
    assert indicators["momentum_12_1_pct"] == pytest.approx(100.0 * signals["mom-01"], abs=0.006)
    assert indicators["off_52w_high_pct"] == pytest.approx(100.0 * signals["mom-03"], abs=0.006)
    assert indicators["sma_200"] == pytest.approx(252.5, abs=0.006)


def test_short_history_gives_nan_and_never_inf():
    close = _linear_closes()
    short = momentum.price_signals(close.tail(200), pd.Series(dtype=float))
    assert all(math.isnan(short[name]) for name in ("mom-01", "mom-02", "mom-03", "mom-04"))
    assert short["mom-07"] == pytest.approx(352.0 / 252.5 - 1.0)
    assert math.isnan(momentum.return_6_1(close.tail(126)))
    assert momentum.return_6_1(close.tail(127)) == pytest.approx(331.0 / 226.0 - 1.0)

    flat = momentum.price_signals(pd.Series(100.0, index=close.index), pd.Series(100.0, index=close.index))
    assert all(not math.isinf(value) for value in flat.values())
    assert math.isnan(flat["mom-04"])  # zero volatility removes the signal instead of dividing by it
    assert flat["mom-01"] == flat["mom-02"] == flat["mom-03"] == flat["mom-07"] == 0.0

    spike = close.copy()
    spike.iloc[100] = 400.0
    assert momentum.price_signals(spike, pd.Series(dtype=float))["mom-03"] == pytest.approx(352.0 / 400.0 - 1.0)


def test_peer_momentum_excludes_the_stock_and_is_nan_without_peers():
    returns = {"AAPL": 0.10, "MSFT": 0.30, "NVDA": 0.50, "NEE": 0.05}
    peers = momentum.peer_momentum(returns, momentum.SECTORS.get)
    assert peers == pytest.approx(
        {"AAPL": 0.40, "MSFT": 0.30, "NVDA": 0.20, "NEE": math.nan}, nan_ok=True
    )
    # A peer without its own return cannot stand in for the group...
    only_one = momentum.peer_momentum({"AAPL": 0.10, "MSFT": math.nan}, momentum.SECTORS.get)
    assert math.isnan(only_one["AAPL"])
    # ...while a name without its own return still reads the peers that have one.
    assert only_one["MSFT"] == pytest.approx(0.10)


def test_residual_signal_equals_the_published_residual_momentum(data_service):
    tickers = ["AAPL", "MSFT", "TLT"]
    day = data_service.calendar[-1]
    questions = build_questions("noul", tickers, "SPY", 5).questions
    client = momentum.MomentumClient(data_service, signals=("mom-06",))

    result = asyncio.run(client.decide({"as_of": day.isoformat()}, questions))

    published = StockSignalClient(data_service, "residual-momentum")
    values = {ticker: published._signals(day, ticker)[0] for ticker in tickers}
    order = sorted(values, key=values.get)
    for position, ticker in enumerate(order, start=1):
        assert result.answers[f"noul_{ticker}"].noul == pytest.approx(_expected(position, len(order)))
    assert result.missing_ids == []


def test_composite_averages_midpoint_ranks_and_skips_missing_signals():
    frame = pd.DataFrame(
        {"a": [3.0, 1.0, 2.0, np.nan], "b": [np.nan, 5.0, 7.0, np.nan], "c": [10.0, 20.0, np.nan, np.nan]},
        index=list("ABCD"),
    )
    scores = momentum.composite(frame)
    assert scores.to_dict() == pytest.approx(
        {
            "A": (2.5 / 3 + 0.5 / 2) / 2,
            "B": (0.5 / 3 + 0.5 / 2 + 1.5 / 2) / 3,
            "C": (1.5 / 3 + 1.5 / 2) / 2,
            "D": math.nan,
        },
        nan_ok=True,
    )
    # Equal values share a rank, and a single name sits in the middle rather than at a top.
    tied = momentum.composite(pd.DataFrame({"a": [1.0, 1.0, 2.0], "b": [5.0, np.nan, np.nan]}, index=list("XYZ")))
    assert tied.to_dict() == pytest.approx({"X": (1.0 / 3 + 0.5) / 2, "Y": 1.0 / 3, "Z": 2.5 / 3})
    only_nan = momentum.composite(pd.DataFrame({"a": [np.nan]}, index=["only"]))
    assert math.isnan(only_nan.iloc[0])
    assert momentum.composite(frame.iloc[:0]).empty


def test_client_ranks_one_signal_and_leaves_names_without_it_unanswered():
    rising = _linear_closes()
    flat = pd.Series(100.0, index=rising.index)
    prices = pd.concat(
        [_bars(rising, "AAPL"), _bars(flat, "MSFT"), _bars(rising.tail(150), "TLT"), _bars(flat, "SPY")],
        ignore_index=True,
    )
    questions = build_questions("all", ["AAPL", "MSFT", "TLT"], "SPY", 5).questions
    client = momentum.MomentumClient(DataService(prices, benchmark="SPY"), signals=("mom-07",))

    result = asyncio.run(client.decide({"as_of": rising.index[-1].date().isoformat()}, questions))

    # TLT has 150 bars, short of the 200 the moving average needs, so it is unanswered.
    high, low = _expected(2, 2), _expected(1, 2)
    assert set(result.missing_ids) == {key for key in questions if key.endswith("_TLT")}
    assert result.answers["noul_AAPL"].noul == pytest.approx(high)
    assert result.answers["noul_MSFT"].noul == pytest.approx(low)
    assert result.answers["choice_AAPL"].choice == "outperform"
    assert result.answers["choice_MSFT"].choice == "underperform"
    assert result.answers["rank_AAPL"].score == pytest.approx(4.0 * high)
    assert result.requests == 0 and result.input_tokens == 0 and result.output_tokens == 0


def test_an_unknown_signal_name_is_rejected(data_service):
    with pytest.raises(ValueError, match="unknown momentum signal"):
        momentum.MomentumClient(data_service, signals=("mom-08",))


def test_a_name_without_a_close_on_the_decision_day_is_unanswered():
    service, day = _service("AAPL")
    questions = build_questions("noul", ["AAPL"], "SPY", 5).questions
    client = momentum.MomentumClient(service)

    result = asyncio.run(client.decide({"as_of": (day + timedelta(days=1)).isoformat()}, questions))

    assert result.answers == {}
    assert result.missing_ids == list(questions)


def test_prices_after_the_decision_date_do_not_change_answers():
    tickers = ["AAPL", "MSFT", "TLT"]
    prices = conftest.make_prices(tickers, start="2020-01-02", end="2022-12-30")
    day, decision = date(2021, 12, 31), {"as_of": "2021-12-31"}
    questions = build_questions("noul", tickers, "SPY", 5).questions
    tampered = prices.assign(
        close=lambda frame: frame["close"].where(frame["date"] <= pd.Timestamp(day), frame["close"] * 0.5)
    )

    full = asyncio.run(momentum.MomentumClient(DataService(prices, benchmark="SPY")).decide(decision, questions))
    after = asyncio.run(
        momentum.MomentumClient(DataService(tampered, benchmark="SPY")).decide(decision, questions)
    )

    assert set(full.answers) == set(questions)
    assert full.answers == after.answers


def test_the_model_is_registered_under_its_own_category():
    config = DecisionConfig(decision_model="momentum")
    assert config.category == "momentum"
    assert config.provider == "local"
    assert config.label.startswith("Momentum (")
    assert config.cost_per_m_input == 0.0 and config.cost_per_m_output == 0.0


def test_make_client_builds_the_momentum_client(data_service):
    settings = Settings(decision=DecisionConfig(decision_model="momentum"))

    assert isinstance(make_client(settings, data=data_service), momentum.MomentumClient)


def test_run_answers_every_question_with_probabilities_between_025_and_075(
    tmp_path, scenario, frozen_data, long_history
):
    settings = Settings(decision=DecisionConfig(decision_model="momentum"))
    client = momentum.MomentumClient(frozen_data[0])

    run_dir = run_offline(tmp_path, scenario, frozen_data, client, settings=settings)

    meta, metrics, decisions = read_run(run_dir)
    assert meta["decision"]["decision_model"] == "momentum"
    assert meta["decision"]["category"] == "momentum"
    assert metrics["answer_coverage"] == 1.0
    assert all(record["error"] is None for record in decisions)
    seen = [row["noul"] for record in decisions for row in record["observed"]]
    assert seen and all(0.25 < value < 0.75 for value in seen)


def test_recorded_probabilities_match_a_hand_computation(tmp_path, scenario, frozen_data, long_history):
    settings = Settings(decision=DecisionConfig(decision_model="momentum"))
    client = momentum.MomentumClient(frozen_data[0], signals=("mom-01",))
    data = frozen_data[0]

    run_dir = run_offline(tmp_path, scenario, frozen_data, client, settings=settings)

    _, _, decisions = read_run(run_dir)
    assert decisions
    for record in decisions:
        day = date.fromisoformat(record["date"])
        returns = {
            row["ticker"]: (lambda closes: closes[-22] / closes[-253] - 1.0)(
                data.window(row["ticker"], day, 253)["close"].to_numpy()
            )
            for row in record["observed"]
        }
        order = sorted(returns, key=returns.get)
        recorded = {row["ticker"]: row["noul"] for row in record["observed"]}
        for position, ticker in enumerate(order, start=1):
            assert recorded[ticker] == pytest.approx(_expected(position, len(order))), (record["date"], ticker)
