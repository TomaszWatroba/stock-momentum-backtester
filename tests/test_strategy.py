"""Signal and portfolio-construction tests."""
import numpy as np
import pandas as pd
import pytest

from config import StrategyParams
from src.backtest import metrics
from src.strategy import momentum


def test_momentum_scores_12_1():
    dates = pd.date_range("2020-01-31", periods=14, freq="ME")
    monthly = pd.DataFrame({"X": np.linspace(100, 230, 14)}, index=dates)
    scores = momentum.momentum_scores(monthly, lookback=12, skip=1)
    # At t=13: P(t-1)=220, P(t-12)=110 -> 100% return
    assert scores["X"].iloc[13] == pytest.approx(220 / 110 - 1)
    assert scores["X"].iloc[:12].isna().all()  # not enough history before that


def test_momentum_rejects_bad_params():
    monthly = pd.DataFrame({"X": [1.0, 2.0]})
    with pytest.raises(ValueError):
        momentum.momentum_scores(monthly, lookback=1, skip=1)


def test_target_weights_top_n_and_eligibility():
    dates = pd.DatetimeIndex(["2020-01-31"])
    scores = pd.DataFrame([[0.5, 0.4, 0.3, 0.2]], index=dates,
                          columns=["A", "B", "C", "D"])
    elig = pd.DataFrame([[True, False, True, True]], index=dates,
                        columns=scores.columns)
    params = StrategyParams(top_n=2, regime_filter=False)

    w = momentum.target_weights(scores, elig, params)
    # B is best-ranked but ineligible -> picks A and C.
    assert w.loc[dates[0], "A"] == pytest.approx(0.5)
    assert w.loc[dates[0], "C"] == pytest.approx(0.5)
    assert w.loc[dates[0], ["B", "D"]].sum() == 0.0


def test_regime_filter_moves_to_cash():
    dates = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])
    scores = pd.DataFrame([[0.5, 0.4], [0.5, 0.4]], index=dates, columns=["A", "B"])
    elig = pd.DataFrame(True, index=dates, columns=scores.columns)
    regime = pd.Series([True, False], index=dates)
    params = StrategyParams(top_n=1)

    w = momentum.target_weights(scores, elig, params, regime)
    assert w.loc[dates[0]].sum() == pytest.approx(1.0)
    assert w.loc[dates[1]].sum() == 0.0


def test_inverse_vol_weighting():
    dates = pd.DatetimeIndex(["2020-01-31"])
    scores = pd.DataFrame([[0.5, 0.4, 0.3]], index=dates, columns=["A", "B", "C"])
    elig = pd.DataFrame(True, index=dates, columns=scores.columns)
    vols = pd.DataFrame([[0.10, 0.30, 0.20]], index=dates, columns=scores.columns)
    params = StrategyParams(top_n=2, regime_filter=False, weighting="inv_vol")

    w = momentum.target_weights(scores, elig, params, vols=vols)
    # A and B selected; inverse-vol split 10:3.33 -> 0.75/0.25
    assert w.loc[dates[0], "A"] == pytest.approx(0.75)
    assert w.loc[dates[0], "B"] == pytest.approx(0.25)
    assert w.loc[dates[0], "C"] == 0.0


def test_require_positive_leaves_slot_in_cash():
    dates = pd.DatetimeIndex(["2020-01-31"])
    scores = pd.DataFrame([[0.5, -0.2, -0.4]], index=dates, columns=["A", "B", "C"])
    elig = pd.DataFrame(True, index=dates, columns=scores.columns)
    params = StrategyParams(top_n=2, regime_filter=False, require_positive=True)

    w = momentum.target_weights(scores, elig, params)
    # Only A qualifies; the second slot stays in cash instead of buying B.
    assert w.loc[dates[0], "A"] == pytest.approx(0.5)
    assert w.loc[dates[0]].sum() == pytest.approx(0.5)


def test_rebalance_plan_actions():
    from src.screener import rebalance_plan
    picks = pd.DataFrame({
        "Weight": [0.6, 0.4],
        "Last price": [50.0, 20.0],
    }, index=pd.Index(["AAA", "BBB"], name="Ticker"))

    plan = rebalance_plan(picks, held=["BBB", "OLD"], capital=10_000,
                          fee_rate=0.001)
    by_ticker = plan.set_index("Ticker")
    assert by_ticker.loc["OLD", "Action"] == "SELL"
    assert by_ticker.loc["BBB", "Action"] == "KEEP"
    assert by_ticker.loc["AAA", "Action"] == "BUY"
    assert by_ticker.loc["AAA", "Target amount"] == pytest.approx(6_000)
    assert by_ticker.loc["AAA", "Shares ≈"] == 120
    assert by_ticker.loc["AAA", "Est. fee"] == pytest.approx(6.0)
    assert list(plan["Action"]) == ["SELL", "KEEP", "BUY"]  # sells first


def test_cagr_doubling():
    dates = pd.date_range("2020-01-01", "2022-01-01", freq="D")
    eq = pd.Series(np.geomspace(1, 4, len(dates)), index=dates)  # doubles yearly
    assert metrics.cagr(eq) == pytest.approx(1.0, rel=0.01)
