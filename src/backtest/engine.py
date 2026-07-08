"""Monthly-rebalance portfolio simulator.

Realism rules:
- Signals use data up to a month-end close; trades execute at the NEXT
  trading day's open (1-day lag, no lookahead).
- Commissions are charged per order: max(rate x order value, broker minimum).
  Small drift adjustments inside a kept position are skipped (no-trade band)
  — trading them would mostly pay minimum fees, and the rebalance planner
  tells the user to leave KEEP positions alone.
- Positions drift between rebalances (no daily re-weighting).
- Delisted holdings are carried at their last known price and closed out
  at the next rebalance.
- Optional capital gains tax (Polish PIT-38 style): realized gains and
  losses net within each calendar year; a net loss carries forward up to
  5 years, usable at most 50% of its original amount per year; the tax for
  year Y is paid at the first rebalance after 30 April of Y+1. Fees are
  treated as deductible costs. Unrealized gains are not taxed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    equity: pd.Series                # daily portfolio value, starts at 1.0
    weights: pd.DataFrame            # target weights actually applied (signal dates)
    turnover: pd.Series              # one-way turnover per rebalance (fraction of portfolio)
    costs: pd.Series                 # cost paid per rebalance (fraction of portfolio)
    fees: pd.Series = field(default=None)  # cost per rebalance in equity units (x initial capital = money)
    taxes: pd.Series = field(default=None)  # tax paid per settlement, equity units
    pending_tax: float = 0.0         # tax accrued on realized gains not yet settled at end
    holdings: pd.DataFrame = field(default=None)  # long format: date, ticker, weight

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().dropna()


class _TaxLedger:
    """Per-calendar-year realized P&L with PIT-38 loss carryforward."""

    CARRY_YEARS = 5
    CARRY_CAP = 0.5  # a carried loss offsets at most 50% of itself per year

    def __init__(self, rate: float):
        self.rate = rate
        self.realized: dict[int, float] = {}
        self.losses: list[dict] = []     # {"year", "original", "remaining"}
        self.settled: set[int] = set()

    def add(self, year: int, pnl: float) -> None:
        self.realized[year] = self.realized.get(year, 0.0) + pnl

    def _settle_year(self, year: int) -> float:
        """Tax due for one year; records a carryforward if it was a loss."""
        self.settled.add(year)
        net = self.realized.get(year, 0.0)
        if net <= 0:
            if net < 0:
                self.losses.append({"year": year, "original": -net, "remaining": -net})
            return 0.0
        offset = 0.0
        for loss in self.losses:
            if not (loss["year"] < year <= loss["year"] + self.CARRY_YEARS):
                continue
            use = min(loss["remaining"], self.CARRY_CAP * loss["original"],
                      net - offset)
            loss["remaining"] -= use
            offset += use
            if offset >= net:
                break
        return self.rate * (net - offset)

    def settle_due(self, on_date: pd.Timestamp) -> float:
        """Tax payable now: all years whose 30-April deadline has passed."""
        due = [y for y in self.realized
               if y not in self.settled and on_date > pd.Timestamp(y + 1, 4, 30)]
        return sum(self._settle_year(y) for y in sorted(due))

    def pending(self) -> float:
        """Tax that would still be owed if the backtest ended today."""
        return sum(self._settle_year(y)
                   for y in sorted(set(self.realized) - self.settled))


VOL_WINDOW = 63       # trading days used to estimate own realized volatility
NO_TRADE_BAND = 0.005  # skip drift adjustments smaller than 0.5% of portfolio


def run_backtest(close: pd.DataFrame, open_: pd.DataFrame,
                 weights: pd.DataFrame, cost_per_side: float,
                 start: str | None = None,
                 vol_target: float | None = None,
                 tax_rate: float | None = None,
                 fee_min: float = 0.0,
                 capital: float | None = None) -> BacktestResult:
    """Simulate the portfolio defined by month-end target `weights`.

    `cost_per_side` is the broker's commission rate per order; `fee_min`
    (in currency) and `capital` (in currency) together model the per-order
    minimum: each order pays max(rate x value, fee_min). Minimums are what
    make small accounts expensive to run.

    With `vol_target` set (annualized, e.g. 0.20), exposure is scaled by
    min(1, target / realized vol of the strategy's own trailing 3 months) —
    the standard momentum-crash defence (Barroso & Santa-Clara 2015).

    With `tax_rate` set (e.g. 0.19 for the Polish Belka tax), realized
    gains are taxed per calendar year with loss netting and carryforward;
    see the module docstring for the exact rules.
    """
    fee_min_units = (fee_min / capital) if (fee_min and capital) else 0.0
    close_ff = close.ffill()
    daily_idx = close_ff.index

    signal_dates = weights.index
    if start is not None:
        signal_dates = signal_dates[signal_dates >= pd.Timestamp(start)]
    signal_dates = signal_dates[signal_dates <= daily_idx[-1]]
    if len(signal_dates) == 0:
        raise ValueError(
            f"No rebalance dates between {start} and {daily_idx[-1].date()} "
            "— widen the backtest window or refresh the market data")

    cash = 1.0
    shares = pd.Series(dtype=float)          # only held tickers, share counts
    basis = pd.Series(dtype=float)           # average cost per share of holdings
    ledger = _TaxLedger(tax_rate) if tax_rate else None
    equity_chunks: list[pd.Series] = []
    turnover_log, cost_log, fee_log, tax_log = {}, {}, {}, {}
    applied_rows, holdings_rows = {}, []

    for i, sig_date in enumerate(signal_dates):
        pos = daily_idx.searchsorted(sig_date, side="right")
        if pos >= len(daily_idx):
            break
        exec_date = daily_idx[pos]

        w = weights.loc[sig_date]
        w = w[w > 0]
        if vol_target is not None and equity_chunks:
            hist = pd.concat(equity_chunks).iloc[-(VOL_WINDOW + 1):]
            realized = hist.pct_change().std() * np.sqrt(252)
            if len(hist) > 21 and realized > 0:
                w = w * min(1.0, vol_target / realized)
        involved = w.index.union(shares.index)
        # Execute at the open; fall back to last close if the open is missing
        # (e.g. suspended stock) so existing positions can still be valued/closed.
        px = open_.loc[exec_date, involved].fillna(close_ff.loc[exec_date, involved])
        px = px.fillna(close_ff.loc[:exec_date, involved].iloc[-1] if len(involved) else px)

        cur_val = (shares.reindex(involved, fill_value=0.0) * px).fillna(0.0)
        port_val = cash + cur_val.sum()

        if ledger is not None:  # pay tax that came due since the last rebalance
            tax_due = ledger.settle_due(exec_date)
            if tax_due > 0:
                port_val -= tax_due
                tax_log[exec_date] = tax_due

        if port_val <= 0:
            # Ruin: fees/taxes exhausted the account — freeze at zero.
            equity_chunks.append(pd.Series(0.0, index=daily_idx[pos:]))
            shares = pd.Series(dtype=float)
            break

        target_val = (w.reindex(involved, fill_value=0.0) * port_val)

        # No-trade band: keep held positions as-is when the adjustment is
        # tiny — those orders would mostly pay the broker minimum.
        trade = target_val - cur_val
        small = ((target_val > 0) & (cur_val > 0)
                 & (trade.abs() < NO_TRADE_BAND * port_val))
        target_val = target_val.where(~small, cur_val)
        trade = target_val - cur_val

        traded = trade.abs().sum()
        orders = trade.abs()[trade.abs() > 1e-12]
        cost = float(np.maximum(orders * cost_per_side, fee_min_units).sum())

        old_sh = shares.reindex(involved, fill_value=0.0)
        new_sh = (target_val / px).where(target_val > 0, 0.0).fillna(0.0)
        if ledger is not None:
            sold = (old_sh - new_sh).clip(lower=0)
            basis_i = basis.reindex(involved).fillna(px)
            ledger.add(exec_date.year, ((px - basis_i) * sold).sum() - cost)
            bought = (new_sh - old_sh).clip(lower=0)
            kept = old_sh - sold
            basis = ((kept * basis_i + bought * px)
                     / new_sh.replace(0, np.nan)).dropna()

        shares = new_sh[new_sh > 0]
        cash = port_val - target_val.sum() - cost

        turnover_log[sig_date] = traded / (2 * port_val) if port_val > 0 else 0.0
        cost_log[sig_date] = cost / port_val if port_val > 0 else 0.0
        fee_log[sig_date] = cost
        applied_rows[sig_date] = w
        for tkr, wt in w.items():
            holdings_rows.append({"date": sig_date, "ticker": tkr, "weight": wt})

        # Value the (drifting) portfolio daily until the next execution date.
        if i + 1 < len(signal_dates):
            nxt = daily_idx.searchsorted(signal_dates[i + 1], side="right")
            nxt = min(nxt, len(daily_idx))
        else:
            nxt = len(daily_idx)
        period = daily_idx[pos:nxt]
        if shares.empty:
            vals = pd.Series(cash, index=period)
        else:
            px_period = close_ff.loc[period, shares.index]
            vals = px_period.mul(shares, axis=1).sum(axis=1) + cash
        equity_chunks.append(vals)

    equity = pd.concat(equity_chunks)
    equity = equity[~equity.index.duplicated(keep="last")].sort_index()
    applied = pd.DataFrame(applied_rows).T.fillna(0.0) if applied_rows else pd.DataFrame()
    holdings = pd.DataFrame(holdings_rows)
    return BacktestResult(
        equity=equity,
        weights=applied,
        turnover=pd.Series(turnover_log, dtype=float),
        costs=pd.Series(cost_log, dtype=float),
        fees=pd.Series(fee_log, dtype=float),
        taxes=pd.Series(tax_log, dtype=float),
        pending_tax=ledger.pending() if ledger is not None else 0.0,
        holdings=holdings,
    )


def benchmark_equity(benchmark: pd.Series, like: pd.Series) -> pd.Series:
    """Buy-and-hold benchmark rebased to 1.0 over the strategy's date range."""
    b = benchmark.reindex(like.index, method="ffill").dropna()
    return b / b.iloc[0]
