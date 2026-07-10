"""Alternative buy-and-hold benchmarks: ETFs (FX-converted) and a deposit.

The point of these is the "is this even worth doing" question: the strategy
has to beat not just its own market index, but the things the user would
realistically do instead — buy SPY/a world ETF and forget it, buy gold, or
leave the money on a bank deposit / in treasury bonds.

All comparisons are money-honest: USD-quoted benchmarks are converted to
PLN for the Polish market (a Polish investor holding SPY carries USDPLN
risk too), and `buy_hold_final` charges the broker's buy+sell commissions
and one capital-gains tax at the final sale (deferral is buy-and-hold's
real advantage over an annually-taxed strategy).
"""
from __future__ import annotations

import pandas as pd

from config import BENCHMARKS, MARKETS
from src.data import yahoo

USDPLN_SYMBOL = "PLN=X"   # Yahoo: how many PLN one USD buys


def convert_currency(series: pd.Series, fx: pd.Series) -> pd.Series:
    """Requote a foreign-currency series into local currency.

    `fx` is the foreign->local rate (e.g. USDPLN for USD series on the
    Polish market); it is forward-filled onto the series' trading days.
    """
    rate = fx.reindex(series.index, method="ffill")
    return (series * rate).dropna()


def deposit_equity(index: pd.DatetimeIndex, annual_rate: float) -> pd.Series:
    """Equity curve of a fixed-rate deposit, compounded continuously
    (annualized so that one calendar year grows by exactly `annual_rate`).
    Pass the after-tax rate: Belka on deposit interest is withheld at each
    capitalization, so rate * (1 - 0.19) approximates a regular account.
    """
    days = (index - index[0]).days
    return pd.Series((1.0 + annual_rate) ** (days / 365.25), index=index)


def load_benchmarks(market: str, symbols: list[str]) -> dict[str, pd.Series]:
    """{display label: close series in the market's own currency}."""
    cfg = MARKETS[market]
    fx = None
    if any(BENCHMARKS[s][1] != cfg.currency for s in symbols):
        fx = yahoo.load_symbol(USDPLN_SYMBOL)
    out: dict[str, pd.Series] = {}
    for sym in symbols:
        name, ccy = BENCHMARKS[sym]
        s = yahoo.load_symbol(sym)
        if ccy != cfg.currency:
            s = convert_currency(s, fx)
            name = f"{name} in {cfg.currency}"
        out[name] = s
    return out


def buy_hold_final(total_return: float, capital: float, fee_rate: float,
                   fee_min: float, tax_rate: float | None) -> float:
    """Money left from buy-once-sell-at-the-end with `capital`.

    Charges one buy and one sell commission (broker minimum applies) and,
    on a taxed account, 19% of the net gain once at the final sale —
    commissions are deductible costs.
    """
    gross = capital * total_return
    fees = max(capital * fee_rate, fee_min) + max(gross * fee_rate, fee_min)
    gain = gross - fees - capital
    tax = (tax_rate or 0.0) * max(gain, 0.0)
    return gross - fees - tax
