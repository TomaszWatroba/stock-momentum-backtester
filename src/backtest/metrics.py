"""Performance metrics for equity curves."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def cagr(equity: pd.Series) -> float:
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0 or equity.iloc[0] <= 0:
        return np.nan
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1


def annual_vol(equity: pd.Series) -> float:
    return equity.pct_change().std() * np.sqrt(TRADING_DAYS)


def sharpe(equity: pd.Series) -> float:
    r = equity.pct_change().dropna()
    return np.nan if r.std() == 0 else r.mean() / r.std() * np.sqrt(TRADING_DAYS)


def sortino(equity: pd.Series) -> float:
    r = equity.pct_change().dropna()
    downside = r[r < 0].std()
    return np.nan if not downside or downside == 0 else r.mean() / downside * np.sqrt(TRADING_DAYS)


def max_drawdown(equity: pd.Series) -> float:
    return (equity / equity.cummax() - 1).min()


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def yearly_returns(equity: pd.Series) -> pd.Series:
    yearly = equity.resample("YE").last()
    first = pd.Series([equity.iloc[0]], index=[equity.index[0]])
    return pd.concat([first, yearly]).pct_change().dropna().rename(
        lambda d: d.year)


def monthly_win_rate(equity: pd.Series) -> float:
    """Share of positive months among months the portfolio was invested
    (flat all-cash months are excluded rather than counted as losses)."""
    m = equity.resample("ME").last().pct_change().dropna()
    m = m[m != 0]
    return np.nan if m.empty else (m > 0).mean()


def summary(equity: pd.Series, label: str, turnover: pd.Series | None = None) -> dict:
    row = {
        "": label,
        "CAGR": cagr(equity),
        "Sharpe": sharpe(equity),
        "Sortino": sortino(equity),
        "Max drawdown": max_drawdown(equity),
        "Annual vol": annual_vol(equity),
        "Monthly win rate": monthly_win_rate(equity),
        "Total return": equity.iloc[-1] / equity.iloc[0] - 1,
    }
    row["Avg monthly turnover"] = turnover.mean() if turnover is not None else np.nan
    return row


def comparison_table(strategy_eq: pd.Series, bench_eq: pd.Series,
                     bench_name: str, turnover: pd.Series | None = None) -> pd.DataFrame:
    rows = [summary(strategy_eq, "Momentum strategy", turnover),
            summary(bench_eq, f"Buy & hold {bench_name}")]
    return pd.DataFrame(rows).set_index("")
