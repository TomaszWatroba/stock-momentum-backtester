"""Central configuration: data locations, universes, costs, strategy defaults."""
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"

BACKTEST_START = "2011-01-01"


@dataclass(frozen=True)
class MarketConfig:
    code: str                 # "us" | "pl"
    name: str
    currency: str
    benchmark: str            # Yahoo symbol of the benchmark index/ETF
    benchmark_name: str
    min_price: float          # filter out penny stocks
    min_median_turnover: float  # median daily value traded (price * volume)
    fee_rate: float           # broker commission per order, fraction
    fee_min: float            # broker minimum per order, in market currency
    # Trade only the K most liquid names at each date (None = no cap).
    # Without this, top-20 momentum on the full US listing tape concentrates
    # in SPAC/meme/ADR manias and loses money; the momentum literature is
    # a large/mid-cap result.
    universe_top_k: int | None = None


# Commissions follow the DM BOŚ (bossa.pl) schedule for stocks:
# GPW 0.38% min 5 PLN per order; US stocks 0.29% min 4 USD per order.
MARKETS = {
    "us": MarketConfig(
        code="us",
        name="United States",
        currency="USD",
        benchmark="SPY",
        benchmark_name="SPY (S&P 500)",
        # Excludes microcaps/penny stocks: with looser filters the strategy
        # chases untradeable movers and blows up in manias (2021-style).
        min_price=5.0,
        min_median_turnover=5_000_000.0,
        fee_rate=0.0029,
        fee_min=4.0,
        universe_top_k=500,
    ),
    "pl": MarketConfig(
        code="pl",
        name="Poland (GPW)",
        currency="PLN",
        # WIG itself is not on Yahoo; EPOL (iShares MSCI Poland, USD) is the
        # closest liquid proxy with history back to 2010.
        benchmark="EPOL",
        benchmark_name="EPOL (MSCI Poland, USD proxy)",
        min_price=1.0,
        min_median_turnover=200_000.0,
        fee_rate=0.0038,
        fee_min=5.0,
    ),
}


# Alternative buy-and-hold benchmarks for the "is this even worth doing"
# comparison: Yahoo symbol -> (display name, quote currency). All have
# history back to at least 2009. USD-quoted series are converted to PLN
# (via USDPLN) when compared against the Polish market.
BENCHMARKS = {
    "SPY": ("S&P 500 (SPY)", "USD"),
    "QQQ": ("Nasdaq-100 (QQQ)", "USD"),
    "ACWI": ("World stocks (ACWI)", "USD"),
    "EPOL": ("Poland (EPOL)", "USD"),
    "GLD": ("Gold (GLD)", "USD"),
}


@dataclass(frozen=True)
class StrategyParams:
    lookback_months: int = 12   # momentum measurement window
    skip_months: int = 1        # skip most recent month (short-term reversal)
    top_n: int = 20             # number of stocks held
    regime_filter: bool = True  # cash when benchmark below its 200d SMA
    regime_sma_days: int = 200
    min_history_months: int = 13
    # --- return/risk enhancements (defaults set by ablation, see README) ---
    vol_adjusted: bool = False        # rank by momentum / stock volatility
    weighting: str = "equal"          # "equal" | "inv_vol"
    require_positive: bool = False    # only hold stocks with positive momentum
    vol_target: float | None = None   # annualized portfolio vol cap, e.g. 0.25
    stock_vol_days: int = 126         # window for per-stock vol estimates


# Ablation (2011–2026, both markets): vol-adjusted scores and inverse-vol
# weighting raised Sharpe everywhere; the 25% vol cap cut US max drawdown by
# ~6pp at unchanged Sharpe. require_positive was neutral — off by default.
DEFAULT_PARAMS = StrategyParams(vol_adjusted=True, weighting="inv_vol",
                                vol_target=0.25)

# Plain 12-1 momentum with none of the enhancements — the comparison anchor.
BASELINE_PARAMS = StrategyParams()
