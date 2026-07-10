"""Momentum screener & backtester dashboard.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (BACKTEST_START, BASELINE_PARAMS, BENCHMARKS,
                    DEFAULT_PARAMS, MARKETS, StrategyParams)
from src import benchmarks as altbench
from src import pipeline, screener
from src.backtest import engine, metrics
from src.data import universe, yahoo

st.set_page_config(page_title="Momentum Screener & Backtester", layout="wide")

DISCLAIMER = (
    "Data: Yahoo Finance (adjusted for splits/dividends). Only currently listed "
    "stocks are available, so backtests carry **survivorship bias** — real-world "
    "results would be somewhat worse than shown. This is a research tool, "
    "not investment advice."
)


# ---------------------------------------------------------------- caching
def _mtime(market: str) -> float:
    p = yahoo.parquet_path(market)
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_resource(show_spinner="Loading price data...")
def get_frames(market: str, mtime: float) -> dict:
    return universe.load_frames(market)


@st.cache_resource(show_spinner="Loading benchmark...")
def get_benchmark(market: str, day: str) -> pd.Series:
    return universe.load_benchmark(market)


@st.cache_resource(show_spinner="Loading comparison benchmarks...")
def get_alt_benchmarks(market: str, symbols: tuple[str, ...],
                       day: str) -> dict[str, pd.Series]:
    return altbench.load_benchmarks(market, list(symbols))


@st.cache_data(show_spinner="Running backtest...")
def run_backtest(market: str, params: StrategyParams, start: str,
                 end: str | None, mtime: float,
                 tax_rate: float | None = None,
                 capital: float | None = None):
    frames = get_frames(market, mtime)
    bench = get_benchmark(market, str(pd.Timestamp.today().date()))
    res, bench_eq = pipeline.run(frames, bench, market, params, start=start,
                                 end=end, tax_rate=tax_rate, capital=capital)
    return res, bench_eq


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Momentum system")
available = [m for m in MARKETS if yahoo.market_status(m)]
market = st.sidebar.radio(
    "Market", list(MARKETS), format_func=lambda m: MARKETS[m].name,
    help="Markets need their data downloaded first (Data tab).")
cfg = MARKETS[market]

capital = st.sidebar.number_input(
    f"Starting capital ({cfg.currency})", min_value=100.0, value=10_000.0,
    step=1_000.0,
    help="All results are shown as what this amount would have become, "
         "after commissions and taxes. Capital size matters: broker minimum "
         "fees (5 PLN / 4 USD per order at Bossa) hit small accounts hardest.")
account = st.sidebar.radio(
    "Account type", ["Regular (19% Belka tax)", "IKE/IKZE (no capital gains tax)"],
    help="IKE/IKZE retirement accounts are exempt from the 19% capital "
         "gains tax — the single biggest boost available to a Polish "
         "investor. Mind the annual contribution limits (not modeled: the "
         "backtest assumes the capital is already in the account). On a "
         "regular account: gains/losses net within each calendar year, net "
         "losses carry forward 5 years (max 50% per year), tax for year Y "
         "is paid end of April Y+1, fees are deductible.")
TAX_RATE = None if account.startswith("IKE") else 0.19
st.sidebar.caption(f"Commissions (Bossa): {cfg.fee_rate:.2%} per order, "
                   f"min {cfg.fee_min:.0f} {cfg.currency}.")

st.sidebar.subheader("Strategy parameters")
lookback = st.sidebar.slider("Momentum lookback (months)", 3, 12,
                             DEFAULT_PARAMS.lookback_months)
skip = st.sidebar.slider("Skip recent months", 0, 2, DEFAULT_PARAMS.skip_months,
                         help="12-1 momentum skips the most recent month to avoid "
                              "short-term reversal.")
top_n = st.sidebar.slider(
    "Stocks held (top N)", 1, 50, DEFAULT_PARAMS.top_n, step=1,
    help="Even 1 works, but the fewer stocks you hold, the more one bad "
         "pick hurts — backtest it before going below ~5.")
regime = st.sidebar.checkbox("Regime filter (cash below 200d SMA)",
                             DEFAULT_PARAMS.regime_filter)
start_year = st.sidebar.slider("Backtest start year", 2011, 2024,
                               int(BACKTEST_START[:4]))

st.sidebar.subheader("Return/risk enhancements")
vol_adj = st.sidebar.checkbox(
    "Volatility-adjusted ranking", DEFAULT_PARAMS.vol_adjusted,
    help="Rank by momentum ÷ volatility instead of raw momentum — prefers "
         "steady climbers over lottery tickets. Raised Sharpe on both markets.")
inv_vol = st.sidebar.checkbox(
    "Inverse-volatility weighting", DEFAULT_PARAMS.weighting == "inv_vol",
    help="Give calmer stocks more capital instead of equal weights.")
req_pos = st.sidebar.checkbox(
    "Only buy rising stocks", DEFAULT_PARAMS.require_positive,
    help="Never buy a stock with negative momentum even if it ranks top-N; "
         "the slot stays in cash. Was neutral in testing.")
vt_options = {"Off": None, "15%": 0.15, "20%": 0.20, "25%": 0.25, "30%": 0.30}
vt_default = next((k for k, v in vt_options.items()
                   if v == DEFAULT_PARAMS.vol_target), "Off")
vt_label = st.sidebar.selectbox(
    "Portfolio volatility cap", list(vt_options),
    index=list(vt_options).index(vt_default),
    help="Scale down exposure when the strategy's own trailing volatility "
         "exceeds this — the standard momentum-crash defence.")

params = StrategyParams(lookback_months=lookback, skip_months=max(skip, 0),
                        top_n=top_n, regime_filter=regime,
                        vol_adjusted=vol_adj,
                        weighting="inv_vol" if inv_vol else "equal",
                        require_positive=req_pos,
                        vol_target=vt_options[vt_label])

# Below this order size the broker minimum makes every trade cost more
# than the percentage rate — small accounts must hold fewer stocks.
fee_breakeven = cfg.fee_min / cfg.fee_rate
if capital / top_n < fee_breakeven:
    st.sidebar.warning(
        f"Position size ≈{capital / top_n:,.0f} {cfg.currency} is below the "
        f"fee breakeven of {fee_breakeven:,.0f} {cfg.currency} — the "
        f"{cfg.fee_min:.0f} {cfg.currency} minimum inflates every order's "
        f"cost. Hold fewer stocks (top N ≤ {max(int(capital // fee_breakeven), 1)}) "
        "or add capital.")
if lookback <= skip:
    st.sidebar.error("Lookback must exceed the skip window.")
    st.stop()
start = f"{start_year}-01-01"

tab_data, tab_bt, tab_robust, tab_screen = st.tabs(
    ["📥 Data", "📈 Backtest", "🔬 Robustness", "🎯 Screener"])


# ---------------------------------------------------------------- data tab
with tab_data:
    st.info(DISCLAIMER)
    cols = st.columns(len(MARKETS))
    for col, m in zip(cols, MARKETS):
        mcfg = MARKETS[m]
        with col:
            st.subheader(mcfg.name)
            status = yahoo.market_status(m)
            if status:
                st.metric("Tickers", status["tickers"])
                st.caption(f"Range: {status['first_date']} → {status['last_date']}  \n"
                           f"Updated: {status['updated']} · {status['rows']:,} rows")
            else:
                st.warning("No data yet — download below.")
            label = "Refresh data" if status else "Download data"
            eta = "~1 min" if m == "pl" else "~20–40 min (thousands of tickers)"
            if st.button(f"{label} ({eta})", key=f"dl_{m}"):
                bar = st.progress(0.0, "Starting...")
                try:
                    meta = yahoo.download_market(
                        m, progress=lambda f, msg: bar.progress(min(f, 1.0), msg))
                    bar.progress(1.0, "Done")
                    get_frames.clear()
                    run_backtest.clear()
                    st.success(f"Downloaded {meta['tickers']} tickers "
                               f"through {meta['last_date']}.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Download failed: {e}")


if market not in available:
    with tab_bt:
        st.warning(f"No data for {cfg.name} yet — use the Data tab first.")
    with tab_robust:
        st.warning(f"No data for {cfg.name} yet — use the Data tab first.")
    with tab_screen:
        st.warning(f"No data for {cfg.name} yet — use the Data tab first.")
    st.stop()

res, bench_eq = run_backtest(market, params, start, None, _mtime(market),
                             TAX_RATE, capital)


# ------------------------------------------------------------ backtest tab
with tab_bt:
    st.subheader(f"{cfg.name}: momentum top-{top_n}, monthly rebalance")
    show_baseline = st.toggle(
        "Compare with plain 12-1 momentum (no enhancements)",
        value=False,
        help="Overlays the unenhanced strategy so you can see what the "
             "sidebar enhancements add.")

    # --- alternative benchmarks: what you would realistically do instead ---
    DEPOSIT = "DEPOSIT"
    alt_opts = [s for s in BENCHMARKS if s != cfg.benchmark] + [DEPOSIT]
    default_extra = ["SPY", DEPOSIT] if market == "pl" else ["ACWI", DEPOSIT]
    col_sel, col_rate = st.columns([3, 1])
    extra = col_sel.multiselect(
        "Also compare against", alt_opts,
        default=[o for o in default_extra if o in alt_opts],
        format_func=lambda s: ("Bank deposit / bonds (fixed rate)"
                               if s == DEPOSIT else BENCHMARKS[s][0]),
        help="Buy-and-hold alternatives the strategy has to beat to be worth "
             "the effort. USD-quoted benchmarks are converted to PLN for the "
             "Polish market — a Polish investor holding them carries USDPLN "
             "currency risk, and the comparison includes it.")
    dep_rate = None
    if DEPOSIT in extra:
        dep_rate = col_rate.number_input(
            "Deposit rate (%/yr)", 0.0, 20.0, 4.0, 0.5,
            help="Gross annual rate of a bank deposit or treasury bonds "
                 "(rolled over). On a regular account the 19% Belka tax on "
                 "interest is deducted automatically.") / 100

    alt_eq: dict[str, pd.Series] = {}    # label -> equity curve (starts at 1)
    alt_money: dict[str, float] = {}     # label -> final money, fees+tax paid
    syms = tuple(s for s in extra if s != DEPOSIT)
    if syms:
        alt_series = get_alt_benchmarks(market, syms,
                                        str(pd.Timestamp.today().date()))
        for name, series in alt_series.items():
            b = engine.benchmark_equity(series, res.equity)
            if b.index[0] > res.equity.index[0] + pd.Timedelta(days=30):
                st.caption(f"⚠️ {name}: data only starts {b.index[0].date()} "
                           "— skipped for this backtest window.")
                continue
            label = f"Buy & hold {name}"
            alt_eq[label] = b
            alt_money[label] = altbench.buy_hold_final(
                b.iloc[-1] / b.iloc[0], capital, cfg.fee_rate, cfg.fee_min,
                TAX_RATE)
    dep_label = None
    if dep_rate is not None:
        net_rate = dep_rate * (1 - TAX_RATE) if TAX_RATE else dep_rate
        dep_label = (f"Bank deposit {dep_rate:.1%}/yr"
                     + (" (after Belka)" if TAX_RATE else ""))
        dep = altbench.deposit_equity(res.equity.index, net_rate)
        alt_eq[dep_label] = dep
        alt_money[dep_label] = capital * dep.iloc[-1]   # no fees, tax in rate

    table = metrics.comparison_table(res.equity, bench_eq, cfg.benchmark_name,
                                     res.turnover)
    eq = pd.DataFrame({"Momentum strategy": res.equity,
                       f"Buy & hold {cfg.benchmark_name}": bench_eq})
    for label, b in alt_eq.items():
        table = pd.concat([table, pd.DataFrame(
            [metrics.summary(b, label)]).set_index("")])
        eq[label] = b.reindex(eq.index).ffill().bfill()
    if dep_label is not None:
        # A riskless curve has ~zero vol; its Sharpe is meaningless noise.
        table.loc[dep_label, ["Sharpe", "Sortino", "Monthly win rate"]] = np.nan
    if show_baseline:
        base_p = StrategyParams(lookback_months=lookback, skip_months=max(skip, 0),
                                top_n=top_n, regime_filter=regime)
        res_b, _ = run_backtest(market, base_p, start, None, _mtime(market),
                                TAX_RATE, capital)
        table = pd.concat([table, pd.DataFrame(
            [metrics.summary(res_b.equity, "Plain 12-1 baseline",
                             res_b.turnover)]).set_index("")])
        eq["Plain 12-1 baseline"] = res_b.equity

    # What the chosen capital would have become, after fees and taxes.
    final_money = ((res.equity.iloc[-1] / res.equity.iloc[0] - res.pending_tax)
                   * capital)
    bench_money = altbench.buy_hold_final(
        bench_eq.iloc[-1] / bench_eq.iloc[0], capital, cfg.fee_rate,
        cfg.fee_min, TAX_RATE)
    fees_money = res.fees.sum() * capital
    tax_money = (res.taxes.sum() + res.pending_tax) * capital
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Final value of {capital:,.0f} {cfg.currency}",
              f"{final_money:,.0f}", delta=f"{final_money - capital:+,.0f}",
              help="After all fees and taxes, including tax accrued but "
                   "not yet due at the end of the backtest.")
    c2.metric("Same money in benchmark", f"{bench_money:,.0f}",
              delta=f"{bench_money - capital:+,.0f}",
              help="Buy & hold, after one buy and one sell commission, taxed "
                   "once on the gain when sold at the end — tax deferral is "
                   "a real advantage of holding.")
    c3.metric("Total fees paid", f"{fees_money:,.0f} {cfg.currency}",
              help="Buy+sell commissions across every rebalance, already "
                   "deducted from the final value.")
    c4.metric("Taxes paid" if TAX_RATE else "Rebalances",
              f"{tax_money:,.0f} {cfg.currency}" if TAX_RATE
              else f"{len(res.turnover)}",
              help="19% of each year's net realized gain, after loss "
                   "offsets. Includes tax still owed at the end."
              if TAX_RATE else None)

    if alt_money:
        st.markdown("**Was it worth it?** — same money in each alternative, "
                    "after all commissions and taxes:")
        money_rows = [
            {"Alternative": "Momentum strategy (this backtest)",
             f"Final value ({cfg.currency})": final_money},
            {"Alternative": f"Buy & hold {cfg.benchmark_name}",
             f"Final value ({cfg.currency})": bench_money},
        ]
        money_rows += [{"Alternative": label,
                        f"Final value ({cfg.currency})": fin}
                       for label, fin in alt_money.items()]
        money = pd.DataFrame(money_rows).set_index("Alternative")
        money["Profit"] = money.iloc[:, 0] - capital
        money["vs strategy"] = money.iloc[:, 0] - final_money
        st.dataframe(money.style.format({
            f"Final value ({cfg.currency})": "{:,.0f}",
            "Profit": "{:+,.0f}",
            "vs strategy": "{:+,.0f}",
        }), use_container_width=True)
        beaten = int((money["vs strategy"].iloc[1:] < 0).sum())
        st.caption(f"The strategy beats {beaten} of {len(money) - 1} "
                   "alternatives on this window. Buy & hold rows pay one "
                   "buy and one sell commission and are taxed once at the "
                   "final sale; the deposit rate is net of Belka tax. "
                   "Remember the strategy also costs monthly attention — "
                   "an alternative within a few percent effectively wins.")

    fmt = {"CAGR": "{:.1%}", "Max drawdown": "{:.1%}", "Annual vol": "{:.1%}",
           "Monthly win rate": "{:.1%}", "Total return": "{:.1%}",
           "Avg monthly turnover": "{:.1%}", "Sharpe": "{:.2f}", "Sortino": "{:.2f}"}
    st.dataframe(table.style.format(fmt, na_rep="—"), use_container_width=True)

    eq = eq.div(eq.iloc[0]) * capital
    fig = px.line(eq, log_y=True,
                  labels={"value": f"Portfolio value ({cfg.currency})", "index": ""})
    fig.update_layout(legend_title_text="", height=450,
                      legend=dict(orientation="h", y=1.05))
    st.plotly_chart(fig, use_container_width=True)

    dd = pd.DataFrame({"Momentum strategy": metrics.drawdown_series(res.equity),
                       "Benchmark": metrics.drawdown_series(bench_eq)})
    fig_dd = px.area(dd, labels={"value": "Drawdown", "index": ""})
    fig_dd.update_layout(legend_title_text="", height=300, yaxis_tickformat=".0%",
                         legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig_dd, use_container_width=True)

    yr = pd.DataFrame({"Momentum strategy": metrics.yearly_returns(res.equity),
                       "Benchmark": metrics.yearly_returns(bench_eq)})
    fig_yr = px.bar(yr, barmode="group", labels={"value": "Return", "index": "Year"})
    fig_yr.update_layout(legend_title_text="", height=300, yaxis_tickformat=".0%")
    st.plotly_chart(fig_yr, use_container_width=True)

    with st.expander("Historical picks (every rebalance)"):
        hold = res.holdings.copy()
        hold["date"] = hold["date"].dt.date
        picks_by_date = (hold.groupby("date")["ticker"]
                         .apply(lambda s: ", ".join(sorted(s))).rename("Portfolio"))
        st.dataframe(picks_by_date.iloc[::-1], use_container_width=True)


# ---------------------------------------------------------- robustness tab
with tab_robust:
    st.subheader("Is the result robust, or curve-fit?")
    st.caption("A strategy worth trading should hold up across nearby parameter "
               "values and out-of-sample. One shining cell in a sea of red = luck.")

    if st.button("Run robustness analysis (may take a few minutes)"):
        lookbacks, tops = [3, 6, 9, 12], [10, 20, 30]
        grid = pd.DataFrame(index=lookbacks, columns=tops, dtype=float)
        prog = st.progress(0.0)
        n_runs = len(lookbacks) * len(tops)
        for i, lb in enumerate(lookbacks):
            for j, tn in enumerate(tops):
                p = dataclasses.replace(params, lookback_months=lb,
                                        skip_months=min(skip, lb - 1), top_n=tn)
                r, _ = run_backtest(market, p, start, None, _mtime(market),
                                    TAX_RATE, capital)
                grid.loc[lb, tn] = metrics.sharpe(r.equity)
                prog.progress((i * len(tops) + j + 1) / n_runs,
                              f"lookback={lb}m, top {tn}")
        prog.empty()

        fig_hm = px.imshow(grid.values.astype(float), text_auto=".2f",
                           x=[f"top {t}" for t in tops],
                           y=[f"{lb} mo" for lb in lookbacks],
                           color_continuous_scale="RdYlGn",
                           labels=dict(color="Sharpe"))
        fig_hm.update_layout(title="Sharpe ratio by lookback × portfolio size",
                             height=400)
        st.plotly_chart(fig_hm, use_container_width=True)

        # Split at 2020 when there's enough runway before it; otherwise at
        # the midpoint of the chosen window, so late start years still work.
        last_year = int(pd.Timestamp.today().year)
        split_year = 2020 if start_year <= 2017 else (start_year + last_year + 1) // 2
        if split_year <= start_year or split_year > last_year:
            st.warning("The backtest window is too short to split into "
                       "in-sample and out-of-sample halves — choose an "
                       "earlier start year.")
            st.stop()
        st.subheader(f"In-sample vs out-of-sample (split at {split_year})")
        r_in, b_in = run_backtest(market, params, start, f"{split_year - 1}-12-31",
                                  _mtime(market), TAX_RATE, capital)
        r_out, b_out = run_backtest(market, params, f"{split_year}-01-01", None,
                                    _mtime(market), TAX_RATE, capital)
        rows = []
        for label, r_, b_ in [(f"In-sample ({start_year}–{split_year - 1})",
                               r_in, b_in),
                              (f"Out-of-sample ({split_year}–now)", r_out, b_out)]:
            rows.append({"Period": label,
                         "Strategy CAGR": metrics.cagr(r_.equity),
                         "Strategy Sharpe": metrics.sharpe(r_.equity),
                         "Strategy MaxDD": metrics.max_drawdown(r_.equity),
                         "Benchmark CAGR": metrics.cagr(b_)})
        io_table = pd.DataFrame(rows).set_index("Period")
        st.dataframe(io_table.style.format(
            {"Strategy CAGR": "{:.1%}", "Strategy Sharpe": "{:.2f}",
             "Strategy MaxDD": "{:.1%}", "Benchmark CAGR": "{:.1%}"}),
            use_container_width=True)


# ------------------------------------------------------------ screener tab
with tab_screen:
    frames = get_frames(market, _mtime(market))
    bench = get_benchmark(market, str(pd.Timestamp.today().date()))
    picks, regime_on, as_of = screener.current_picks(frames, bench, market, params)

    st.subheader(f"Today's top {top_n} momentum picks — {cfg.name}")
    st.caption(f"As of {as_of.date()} · what the strategy would hold if "
               "rebalancing today.")
    if regime_on:
        st.success(f"Regime: RISK-ON — {cfg.benchmark_name} is above its 200d SMA.")
    else:
        st.error(f"Regime: RISK-OFF — {cfg.benchmark_name} is below its 200d SMA. "
                 "The strategy would sit in cash despite the ranking below.")

    shopping = picks.copy()
    shopping.insert(1, f"Buy for ({cfg.currency})", shopping["Weight"] * capital)
    shopping.insert(2, "Shares ≈", (shopping[f"Buy for ({cfg.currency})"]
                                    // shopping["Last price"]).astype("Int64"))
    st.dataframe(shopping.style.format({
        "Weight": "{:.1%}",
        f"Buy for ({cfg.currency})": "{:,.0f}",
        "Momentum (12-1)": "{:+.1%}",
        "Volatility (ann.)": "{:.0%}",
        "Last price": "{:.2f}",
        "% off 52w high": "{:+.1%}",
        f"Median daily turnover ({cfg.currency})": "{:,.0f}",
    }), use_container_width=True, height=min(740, 60 + 36 * len(shopping)))
    buy_amounts = shopping[f"Buy for ({cfg.currency})"]
    buy_fees = float(np.maximum(buy_amounts * cfg.fee_rate, cfg.fee_min).sum())
    min_hit = int((buy_amounts * cfg.fee_rate < cfg.fee_min).sum())
    note = (f" — the {cfg.fee_min:.0f} {cfg.currency} minimum applies to "
            f"{min_hit} of {len(shopping)} orders; fewer stocks or more "
            "capital would be cheaper" if min_hit else "")
    st.caption(f"Estimated commissions to buy this portfolio with "
               f"{capital:,.0f} {cfg.currency}: ~{buy_fees:,.0f} {cfg.currency} "
               f"(Bossa: {cfg.fee_rate:.2%}/order, min {cfg.fee_min:.0f} "
               f"{cfg.currency}){note}.")

    st.divider()
    st.subheader("Monthly rebalance planner")
    st.markdown(
        f"""**The routine:** on the **last trading day of each month** (next
one closes the current month), refresh the data, open this tab, enter what
you hold, and make only the trades listed — everything else stays put. If
the regime turns **RISK-OFF**, the plan is to sell everything and wait in
cash; that rule is what kept backtest drawdowns survivable.""")
    held = st.multiselect(
        "Stocks you currently hold",
        options=sorted(frames["close"].columns),
        help="Pick from all tickers in this market. Leave empty if you're "
             "starting fresh — then everything below is a BUY.")
    if regime_on:
        plan = screener.rebalance_plan(picks, held, capital, cfg.fee_rate,
                                       cfg.fee_min)
        n_trades = (plan["Action"] != "KEEP").sum()
        st.dataframe(plan.style.format({
            "Target amount": "{:,.0f}",
            "Est. fee": "{:,.2f}",
        }, na_rep="—"), use_container_width=True, hide_index=True,
            height=min(740, 60 + 36 * len(plan)))
        st.caption(f"{n_trades} trades needed; KEEP rows cost nothing. "
                   "SELL amounts depend on your position size, so they're "
                   "shown without numbers.")
    else:
        if held:
            st.error("Regime is RISK-OFF → the plan is simple: **sell "
                     "everything** ({}) and hold cash until the benchmark "
                     "recovers above its 200-day average.".format(", ".join(held)))
        else:
            st.info("Regime is RISK-OFF → stay in cash. Check back after "
                    "month-end; buy only once the benchmark is back above "
                    "its 200-day average.")

st.caption(DISCLAIMER)
