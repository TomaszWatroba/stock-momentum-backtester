# Momentum Screener & Backtester

Finds stocks with strong price momentum on the **US** and **Polish (GPW)** markets,
and backtests the tactic over ~15 years before you risk money on it.

## Quick start

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Then in the browser:
1. **📥 Data** — download market data (Poland ~1 min, US ~20–40 min; free, from
   Yahoo Finance). Re-run occasionally to refresh; interrupted downloads resume.
2. **📈 Backtest** — set your starting capital in the sidebar and see what it
   would have become in actual money, after all buy/sell fees (fees paid are
   shown separately). Equity curve vs benchmark, drawdowns, yearly returns —
   plus a **"was it worth it?" comparison** against alternatives you could
   have bought instead (see below).
3. **🔬 Robustness** — parameter heatmap + in-sample/out-of-sample split. Use this
   before believing any backtest number.
4. **🎯 Screener** — what to buy *today* with your capital (amounts, share
   counts, fee estimate), plus a **monthly rebalance planner**: enter what you
   already hold and get a SELL / KEEP / BUY trade list. The routine: revisit on
   the last trading day of each month and make only the listed trades.

## The strategy

Classic **12-1 cross-sectional momentum**, the most-documented equity anomaly:

- Each month-end, rank all liquid stocks by their return over the past 12 months,
  skipping the most recent month (short-term reversal).
- Hold the top 20; rebalance monthly.
- **Regime filter:** when the market index (SPY / EPOL) closes below its 200-day
  moving average, go fully to cash — this is what limits bear-market damage.
- Realism: trades execute at the *next day's open* (no lookahead), commissions
  follow the Bossa schedule below (percentage + per-order minimum), positions
  drift between rebalances.
- **Universe:** liquid stocks only — and on the US market, only the **500 most
  liquid names at each date** (point-in-time, no lookahead). Without that cap,
  top-20 momentum on the full US tape chases SPAC/meme/ADR manias and loses
  money; the momentum edge documented in the literature is a large/mid-cap
  result. The Polish list ships with the tool (`src/data/yahoo.py`); put one
  ticker per line in `data/pl_tickers.txt` to extend it.

### Enhancements (on by default, each toggleable in the sidebar)

Every enhancement was ablation-tested on both markets over 2011–2026 before
becoming a default; anything that didn't help stayed off (Sharpe figures
below are from the original test snapshot — re-run the Robustness tab to
re-measure on current data):

| Enhancement | Effect (tested) | Default |
|---|---|---|
| Volatility-adjusted ranking (momentum ÷ vol) | Sharpe up on both markets, US OOS Sharpe 0.56→0.77 | **on** |
| Inverse-volatility weighting | Sharpe up on both markets | **on** |
| Portfolio vol cap 25% (Barroso–Santa-Clara) | US max drawdown −41%→−35% at same Sharpe; no effect PL | **on** |
| Only buy rising stocks | neutral | off |

Use the *"Compare with plain 12-1 momentum"* toggle in the Backtest tab to see
what the enhancements add on any parameter set.

## Layout

```
app.py                  Streamlit dashboard
config.py               markets, costs, liquidity filters, strategy defaults
src/data/yahoo.py       price downloads (Yahoo Finance), parquet cache in data/
src/data/universe.py    liquidity filters, benchmark loading
src/strategy/momentum.py signals: momentum ranks + regime filter
src/backtest/engine.py  monthly-rebalance simulator
src/backtest/metrics.py CAGR, Sharpe, drawdown, ...
src/screener.py         today's picks
tests/                  engine tests with hand-computed expectations
```

Run tests: `.venv\Scripts\python.exe -m pytest tests -q`

## "Was it worth it?" — alternative benchmarks

Beating the local index isn't the bar; beating *what you'd realistically do
instead* is. The Backtest tab compares the strategy, money-for-money, against
a selectable set of buy-and-hold alternatives:

- **S&P 500 (SPY)**, **Nasdaq-100 (QQQ)**, **World stocks (ACWI)**,
  **Poland (EPOL)**, **Gold (GLD)** — each charged one buy and one sell
  commission (Bossa schedule, minimums included) and taxed once at the final
  sale, so buy-and-hold keeps its real tax-deferral advantage.
- **Bank deposit / treasury bonds** at a rate you set — the Belka tax on
  interest is deducted for regular accounts. This is the "do nothing" floor.

For the Polish market, USD-quoted benchmarks are **converted to PLN via the
USDPLN rate**: a Polish investor holding SPY carries currency risk, and the
comparison includes it. Typical finding on the data snapshot of 2026-07:
Polish momentum beats EPOL and a deposit decisively, but simply buying SPY
in PLN beat it — worth knowing before committing to a monthly routine.

## Fees (DM BOŚ / bossa.pl schedule)

Commissions are modeled per order with the broker minimum, because the
minimum is what actually hurts: GPW stocks **0.38% (min 5 PLN)**, US stocks
**0.29% (min 4 USD)**. Orders whose percentage fee would be below the minimum
pay the minimum — so the effective cost explodes for small position sizes
(breakeven ≈ 1,316 PLN / 1,379 USD per order). Small drift adjustments inside
kept positions are skipped (matching the planner's "KEEP costs nothing").

Measured on the Polish market (default strategy, 19% tax, data as of
2026-07): with **5,000 PLN and 20 stocks the minimum fees destroy the
account entirely**; holding 10 stocks beats holding 20 at every tested size
(10k: 33.5k vs 22.2k; 25k: 95.0k vs 87.3k final). The sidebar warns when
your position size falls below the fee breakeven.

## Taxes (Polish PIT-38, on by default)

The backtest models the 19% Belka tax properly: realized gains and losses net
within each calendar year, a net loss carries forward up to 5 years (max 50%
of it per usable year), tax for year Y is paid at the end of April Y+1, and
fees are deductible. Unrealized gains stay untaxed until sold. The benchmark
comparison taxes buy-and-hold once, at the final sale — deferral is a real
advantage of holding, and the dashboard shows it honestly.

Measured impact (10,000 starting capital, 2011–2026, default strategy,
data snapshot 2026-07):

| | Strategy after tax | Buy & hold after tax |
|---|---|---|
| Poland | **22,222 PLN** | 16,302 PLN |
| US | 19,385 USD | **62,582 USD** |

Takeaway for a Polish taxpayer: the edge survives taxes on the Polish market,
but on the US market the annual tax realization plus per-order minimums hand
the win — by a wide margin — to buy-and-hold SPY. (These numbers move with
the data snapshot and universe list; treat the *comparison*, not the exact
figures, as the result.)

**IKE/IKZE:** the sidebar has an account-type switch — IKE/IKZE retirement
accounts pay **no capital gains tax at all**, which removes the strategy's
biggest handicap (IKZE additionally deducts contributions from income tax).
Annual contribution limits are not modeled; the backtest assumes the capital
is already inside the account. For an active strategy like this one, running
it inside an IKE/IKZE is the single most valuable optimization available.

## Honest caveats

- **Survivorship bias**: Yahoo only has currently listed stocks, so backtests
  look better than reality (delisted losers are missing).
- **Momentum crashes**: the strategy concentrates in hot stocks and can draw
  down hard when manias unwind (see 2021–22 in the US backtest). The liquidity
  filter (min $5 price, $5M daily turnover) exists to limit this — loosening it
  makes backtests wilder and less tradeable.
- Yahoo rate-limits aggressively after large downloads; if a fetch fails with
  "Too Many Requests", wait a few minutes.
- Past performance does not guarantee future results. This is a research tool,
  not investment advice.
