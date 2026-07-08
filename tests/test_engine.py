"""Engine tests on a synthetic dataset where results can be hand-computed."""
import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import run_backtest

DATES = pd.bdate_range("2020-01-01", "2020-04-30")
TICKERS = ["A", "B", "C"]


def make_prices(values: dict) -> pd.DataFrame:
    df = pd.DataFrame(index=DATES, columns=TICKERS, dtype=float)
    for tkr, v in values.items():
        df[tkr] = v
    return df


def month_end(month: int) -> pd.Timestamp:
    return DATES[DATES.month == month][-1]


def test_two_rebalances_with_costs():
    # A flat at 10; B flat at 10 then doubles to 20 mid-February.
    close = make_prices({"A": 10.0, "C": 5.0})
    close["B"] = np.where(DATES < "2020-02-17", 10.0, 20.0)
    open_ = close.copy()

    weights = pd.DataFrame(0.0, index=[month_end(1), month_end(2)], columns=TICKERS)
    weights.loc[month_end(1), ["A", "B"]] = 0.5   # buy A+B after January
    weights.loc[month_end(2), "B"] = 1.0          # all-in B after February

    res = run_backtest(close, open_, weights, cost_per_side=0.01)

    # Exec 1 (Feb 3): buy 1.00 of stock, cost 0.01 -> equity 0.99
    assert res.equity.loc["2020-02-03"] == pytest.approx(0.99)
    # After B doubles: 0.5*1 (A) + 0.5*2 (B) - 0.01 = 1.49
    assert res.equity.loc["2020-02-28"] == pytest.approx(1.49)
    # Exec 2 (Mar 2): sell A (0.5), top up B (0.49) -> traded 0.99, cost 0.0099
    assert res.equity.iloc[-1] == pytest.approx(1.49 - 0.0099)

    # One-way turnover: full buy = 0.5; then 0.99 traded on 1.49 portfolio.
    assert res.turnover.iloc[0] == pytest.approx(0.5)
    assert res.turnover.iloc[1] == pytest.approx(0.99 / (2 * 1.49))

    # Fees in equity units: x initial capital = money paid in commissions.
    assert res.fees.iloc[0] == pytest.approx(0.01)
    assert res.fees.iloc[1] == pytest.approx(0.0099)


def test_execution_lag_prevents_lookahead():
    # B closes January at 10 but gaps up to 12 at the next open. A correct
    # engine buys at 12 (no lookahead), so the jump gives no profit.
    close = make_prices({"A": 10.0, "C": 5.0})
    close["B"] = np.where(DATES <= month_end(1), 10.0, 12.0)
    open_ = close.copy()

    weights = pd.DataFrame(0.0, index=[month_end(1)], columns=TICKERS)
    weights.loc[month_end(1), "B"] = 1.0

    res = run_backtest(close, open_, weights, cost_per_side=0.01)
    assert res.equity.iloc[-1] == pytest.approx(0.99)  # only the cost, no gap profit


def test_all_cash_when_weights_zero():
    close = make_prices({"A": 10.0, "B": 10.0, "C": 5.0})
    weights = pd.DataFrame(0.0, index=[month_end(1), month_end(2)], columns=TICKERS)

    res = run_backtest(close, close.copy(), weights, cost_per_side=0.01)
    assert (res.equity == 1.0).all()          # never invested, never charged
    assert res.turnover.sum() == 0.0


def test_vol_target_scales_down_exposure():
    # A oscillates +/-5% daily (~80% annualized vol). With a 20% vol target,
    # the second rebalance should cut exposure to roughly a quarter.
    close = make_prices({"B": 10.0, "C": 5.0})
    wiggle = np.where(np.arange(len(DATES)) % 2 == 0, 1.0, 1.05)
    close["A"] = 100.0 * wiggle
    open_ = close.copy()

    rebals = [month_end(1), month_end(2), month_end(3)]
    weights = pd.DataFrame(0.0, index=rebals, columns=TICKERS)
    weights.loc[rebals, "A"] = 1.0

    full = run_backtest(close, open_, weights, cost_per_side=0.0)
    capped = run_backtest(close, open_, weights, cost_per_side=0.0, vol_target=0.20)

    def april_swing(res):
        april = res.equity.loc["2020-04-02":]
        return april.pct_change().abs().max()

    assert april_swing(full) == pytest.approx(0.05, rel=0.05)
    assert april_swing(capped) < 0.02  # exposure scaled well below 40%


def test_minimum_fee_applies_to_small_orders():
    # Two tiny 2% positions on 10k capital: 200 each, rate fee would be
    # 0.76 but the 5-unit broker minimum (0.0005 in equity units) applies.
    close = make_prices({"A": 10.0, "B": 10.0, "C": 5.0})
    weights = pd.DataFrame(0.0, index=[month_end(1)], columns=TICKERS)
    weights.loc[month_end(1), ["A", "B"]] = 0.02

    res = run_backtest(close, close.copy(), weights, cost_per_side=0.0038,
                       fee_min=5.0, capital=10_000)
    assert res.fees.iloc[0] == pytest.approx(2 * 5.0 / 10_000)


def test_no_trade_band_skips_tiny_drift_adjustments():
    # Same 50/50 target twice; A drifts +0.4% between rebalances — inside
    # the 0.5% band, so the second rebalance makes no trades and pays nothing.
    close = make_prices({"B": 10.0, "C": 5.0})
    close["A"] = np.where(DATES <= month_end(2), 10.0, 10.04)
    open_ = close.copy()

    weights = pd.DataFrame(0.0, index=[month_end(1), month_end(2)], columns=TICKERS)
    weights.loc[:, ["A", "B"]] = 0.5

    res = run_backtest(close, open_, weights, cost_per_side=0.001)
    assert res.fees.iloc[1] == 0.0
    assert res.turnover.iloc[1] == 0.0


def test_tax_nets_gains_and_losses_settles_after_april():
    # Buy A and B in Feb 2020; A doubles, B halves; sell both in July 2020.
    # 2020 net realized gain = +0.5 (A) - 0.25 (B) = +0.25 -> 19% tax = 0.0475,
    # payable at the first rebalance after 30 Apr 2021.
    dates = pd.bdate_range("2020-01-01", "2021-06-30")
    close = pd.DataFrame(index=dates, columns=TICKERS, dtype=float)
    close["C"] = 5.0
    close["A"] = np.where(dates < "2020-04-01", 10.0, 20.0)
    close["B"] = np.where(dates < "2020-04-01", 10.0, 5.0)
    open_ = close.copy()

    def me(y, m):
        sub = dates[(dates.year == y) & (dates.month == m)]
        return sub[-1]

    weights = pd.DataFrame(0.0, index=[me(2020, 1), me(2020, 6), me(2021, 4)],
                           columns=TICKERS)
    weights.loc[me(2020, 1), ["A", "B"]] = 0.5

    res = run_backtest(close, open_, weights, cost_per_side=0.0, tax_rate=0.19)
    # After selling: 1 + 0.5 - 0.25 = 1.25; May 2021 rebalance pays the tax.
    assert res.equity.loc["2021-04-30"] == pytest.approx(1.25)
    assert res.taxes.sum() == pytest.approx(0.19 * 0.25)
    assert res.equity.iloc[-1] == pytest.approx(1.25 - 0.0475)
    assert res.pending_tax == pytest.approx(0.0)


def test_unsettled_tax_reported_as_pending():
    # Same trades, but the backtest ends before the April 2021 deadline:
    # equity keeps the full 1.25 and the owed tax shows up as pending.
    dates = pd.bdate_range("2020-01-01", "2020-12-31")
    close = pd.DataFrame(index=dates, columns=TICKERS, dtype=float)
    close["C"] = 5.0
    close["A"] = np.where(dates < "2020-04-01", 10.0, 20.0)
    close["B"] = 10.0
    open_ = close.copy()

    jan = dates[dates.month == 1][-1]
    jun = dates[dates.month == 6][-1]
    weights = pd.DataFrame(0.0, index=[jan, jun], columns=TICKERS)
    weights.loc[jan, "A"] = 1.0

    res = run_backtest(close, open_, weights, cost_per_side=0.0, tax_rate=0.19)
    assert res.equity.iloc[-1] == pytest.approx(2.0)   # gain untaxed so far
    assert res.taxes.sum() == 0.0
    assert res.pending_tax == pytest.approx(0.19 * 1.0)


def test_loss_carryforward_offsets_next_year_gain():
    # 2020: realize a 0.5 loss. 2021: realize a 0.2 gain. The carried loss
    # (usable up to 50% of 0.5 = 0.25 per year) fully covers it -> no tax.
    dates = pd.bdate_range("2020-01-01", "2022-06-30")
    close = pd.DataFrame(index=dates, columns=TICKERS, dtype=float)
    close["C"] = 5.0
    close["A"] = np.where(dates < "2020-04-01", 10.0, 5.0)    # loses 50%
    close["B"] = np.select([dates < "2021-01-01", dates < "2021-04-01"],
                           [10.0, 10.0], default=12.0)         # gains 20% in 2021
    open_ = close.copy()

    def me(y, m):
        sub = dates[(dates.year == y) & (dates.month == m)]
        return sub[-1]

    weights = pd.DataFrame(0.0, index=[me(2020, 1), me(2020, 6),
                                       me(2020, 12), me(2021, 6), me(2022, 5)],
                           columns=TICKERS)
    weights.loc[me(2020, 1), "A"] = 1.0   # buy A, sell at 50% loss in July
    weights.loc[me(2020, 12), "B"] = 1.0  # buy B, sell at +20% in July 2021
    res = run_backtest(close, open_, weights, cost_per_side=0.0, tax_rate=0.19)
    assert res.taxes.sum() == pytest.approx(0.0)
    assert res.pending_tax == pytest.approx(0.0)


def test_delisted_holding_carried_then_sold():
    # B stops trading Feb 10; engine should carry it at the last close and
    # close it out at the March rebalance without crashing or losing value.
    close = make_prices({"A": 10.0, "C": 5.0})
    close["B"] = 10.0
    close.loc[close.index > "2020-02-10", "B"] = np.nan
    open_ = close.copy()

    weights = pd.DataFrame(0.0, index=[month_end(1), month_end(2)], columns=TICKERS)
    weights.loc[month_end(1), "B"] = 1.0
    weights.loc[month_end(2), "A"] = 1.0

    res = run_backtest(close, open_, weights, cost_per_side=0.0)
    assert np.isfinite(res.equity).all()
    assert res.equity.iloc[-1] == pytest.approx(1.0)  # flat prices, zero cost
