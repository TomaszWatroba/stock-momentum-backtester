"""Price downloads from Yahoo Finance with a resumable parquet cache.

Layout in data/:
    {market}.parquet        wide table, columns "field|TICKER" for
                            field in {close, open, turnover}
    {market}_meta.json      download progress + summary shown in the Data tab
    {market}_bench.parquet  benchmark close series

Downloads run in batches; progress is flushed to disk every few batches, and
the meta file keeps the list of tickers still pending — an interrupted
download resumes where it stopped. Prices are auto-adjusted for splits and
dividends (turnover uses the same adjusted close, which is a fine
approximation for a liquidity filter).

Ticker universes:
- US: NASDAQ Trader symbol directories (all NASDAQ/NYSE/AMEX listings),
  minus ETFs, test issues, warrants/rights/units/preferreds.
- PL: built-in list of GPW companies (Yahoo ".WA" suffix). Yahoo has no
  queryable GPW directory, so the list is static; unknown/delisted tickers
  simply come back empty and are skipped. Put one ticker per line in
  data/pl_tickers.txt to replace the built-in list.
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import certifi
import pandas as pd
from curl_cffi import requests as curl_requests

from config import DATA_DIR, MARKETS


def _ensure_ca_bundle() -> None:
    """Trust a TLS-intercepting antivirus/proxy root cert if one is present.

    Avast (and corporate proxies) re-sign all HTTPS traffic with their own
    root CA. Browsers get it from the Windows cert store; Python's certifi
    bundle doesn't, so every download fails with CERTIFICATE_VERIFY_FAILED.
    NODE_EXTRA_CA_CERTS reliably points at the interceptor's cert when one
    is active — append it to a certifi copy and point curl at that.
    """
    if os.environ.get("CURL_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE"):
        return
    extra = os.environ.get("NODE_EXTRA_CA_CERTS")
    if not extra or not Path(extra).exists():
        return
    try:
        bundle = DATA_DIR / "ca-bundle.pem"
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        bundle.write_text(Path(certifi.where()).read_text()
                          + "\n" + Path(extra).read_text())
        os.environ["CURL_CA_BUNDLE"] = str(bundle)
        os.environ["SSL_CERT_FILE"] = str(bundle)
    except OSError:
        pass


_ensure_ca_bundle()
import yfinance as yf  # noqa: E402  (must see the CA env vars at import)

# 12-month momentum + vol windows need runway before BACKTEST_START (2011).
DOWNLOAD_START = "2009-06-01"
BATCH_SIZE = 50
FLUSH_EVERY = 5          # write parquet+meta every N batches (resume granularity)
RATE_PAUSE = 1.0         # polite pause between batches
COOLDOWN = 60            # after an empty batch — usually Yahoo rate-limiting
FIELDS = ("close", "open", "turnover")

NASDAQ_LISTS = (
    "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
    "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
)
# Security-name patterns that are not common stock.
_NON_COMMON = re.compile(
    r"warrant|right|unit\b|preferred|preference|depositary|% |notes? due|"
    r"\bETN\b|beneficial interest|trust preferred", re.I)

# GPW tickers (Yahoo suffix .WA added at download time). Roughly the WIG20 +
# mWIG40 + sWIG80 space; anything below the 200k PLN/day turnover filter
# would be excluded by eligibility anyway. Failures are skipped silently.
PL_TICKERS = [
    "11B", "ABE", "ACG", "ACP", "AGO", "ALE", "ALR", "AMB", "AMC", "APR",
    "APT", "ARH", "ASB", "ASE", "AST", "ATC", "ATG", "ATT", "BDX", "BFT",
    "BHW", "BIO", "BML", "BNP", "BOS", "BOW", "BRS", "CAR", "CCC", "CDR",
    "CIE", "CIG", "CMP", "CMR", "CNT", "COG", "CPS", "CRJ", "DAT", "DBC",
    "DCR", "DNP", "DOM", "DVL", "EAT", "ECH", "ENA", "ENT", "ERB", "EUR",
    "FMF", "FRO", "FTE", "GEA", "GPW", "GRN", "GTC", "HUG", "IMC", "INK",
    "JSW", "KER", "KGH", "KGN", "KRU", "KTY", "KVT", "LBW", "LPP", "LWB",
    "MAB", "MBK", "MCI", "MDG", "MFO", "MIL", "MLS", "MNC", "MRB", "MRC",
    "NEU", "NWG", "OND", "OPL", "OPN", "PBX", "PCF", "PCO", "PCR", "PEO",
    "PEP", "PGE", "PHN", "PKN", "PKO", "PKP", "PLW", "PXM", "PZU", "RBW",
    "RVU", "SEL", "SGN", "SKA", "SLV", "SNT", "SPL", "STP", "STX", "TEN",
    "TIM", "TOR", "TPE", "TXT", "UNT", "VGO", "VOX", "VRG", "WLT", "WPL",
    "XTB", "ZAB", "ZEP", "ZUE",
]


# ---------------------------------------------------------------- paths/meta
def parquet_path(market: str) -> Path:
    return DATA_DIR / f"{market}.parquet"


def _meta_path(market: str) -> Path:
    return DATA_DIR / f"{market}_meta.json"


def _bench_path(market: str) -> Path:
    return DATA_DIR / f"{market}_bench.parquet"


def _read_meta(market: str) -> dict | None:
    p = _meta_path(market)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def market_status(market: str) -> dict | None:
    """Cached-data summary for the Data tab, or None if nothing downloaded."""
    meta = _read_meta(market)
    if not meta or not parquet_path(market).exists():
        return None
    return meta


# ---------------------------------------------------------------- universes
def _us_ticker_list() -> list[str]:
    tickers: set[str] = set()
    for url in NASDAQ_LISTS:
        # curl_cffi, not requests: Python 3.13's strict cert checks reject
        # antivirus MITM certs (Avast) that curl accepts.
        text = curl_requests.get(url, timeout=60).text
        lines = [l for l in text.splitlines() if "|" in l]
        header = lines[0].split("|")
        sym_col = 0                       # Symbol / ACT Symbol
        etf_col = header.index("ETF")
        test_col = header.index("Test Issue")
        name_col = header.index("Security Name")
        for line in lines[1:]:
            f = line.split("|")
            if len(f) <= max(etf_col, test_col):
                continue
            sym, name = f[sym_col].strip(), f[name_col]
            if f[etf_col] != "N" or f[test_col] != "N":
                continue
            if not sym or "$" in sym or _NON_COMMON.search(name):
                continue
            # 5th-char suffixes on NASDAQ: W(arrant), R(ight), U(nit).
            if len(sym) == 5 and sym.isalpha() and sym[-1] in "WRU":
                continue
            tickers.add(sym.replace(".", "-"))   # BRK.B -> BRK-B for Yahoo
    if len(tickers) < 1000:
        raise RuntimeError("US ticker directory looks truncated — try again.")
    return sorted(tickers)


def _pl_ticker_list() -> list[str]:
    override = DATA_DIR / "pl_tickers.txt"
    if override.exists():
        raw = [l.strip().upper() for l in override.read_text().splitlines()]
        base = [t for t in raw if t and not t.startswith("#")]
    else:
        base = PL_TICKERS
    return sorted({t if t.endswith(".WA") else f"{t}.WA" for t in base})


def _ticker_list(market: str) -> list[str]:
    return _us_ticker_list() if market == "us" else _pl_ticker_list()


# ---------------------------------------------------------------- store I/O
def _sanitize(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Drop corrupt Yahoo prints that would poison the backtest.

    Yahoo data for smaller US names contains zero prices, opens wildly
    inconsistent with the same day's close, and one-day spikes that revert
    immediately (bad adjustment factors). Any of these makes the engine
    trade at a fantasy price, so they become NaN (the engine falls back to
    the last real close).
    """
    close, open_ = frames["close"], frames["open"]
    close = close.where(close > 0)
    open_ = open_.where(open_ > 0)
    ratio = open_ / close
    open_ = open_.where((ratio > 0.4) & (ratio < 2.5))
    r_prev = close / close.shift(1)
    r_next = close.shift(-1) / close
    spike = ((r_prev > 3) & (r_next < 1 / 3)) | ((r_prev < 1 / 3) & (r_next > 3))
    frames["close"] = close.where(~spike)
    frames["open"] = open_
    frames["turnover"] = frames["turnover"].where(frames["turnover"] > 0)
    return frames


def load_prices(market: str) -> dict[str, pd.DataFrame]:
    """Wide frames {close, open, turnover}, each date x ticker."""
    p = parquet_path(market)
    if not p.exists():
        raise FileNotFoundError(
            f"No cached data for market '{market}' — download it in the Data tab first.")
    df = pd.read_parquet(p)
    df.index = pd.DatetimeIndex(df.index)
    frames = {}
    for field in FIELDS:
        pre = field + "|"
        cols = [c for c in df.columns if c.startswith(pre)]
        sub = df[cols].copy()
        sub.columns = [c[len(pre):] for c in cols]
        frames[field] = sub.sort_index(axis=1)
    return _sanitize(frames)


def _save_store(market: str, frames: dict[str, pd.DataFrame]) -> None:
    parts = []
    for field in FIELDS:
        f = frames[field].copy()
        f.columns = [f"{field}|{c}" for c in f.columns]
        parts.append(f)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Temp + rename so a concurrent reader never sees a half-written file.
    tmp = parquet_path(market).with_suffix(".parquet.tmp")
    pd.concat(parts, axis=1).sort_index().to_parquet(tmp)
    tmp.replace(parquet_path(market))


def _write_meta(market: str, frames: dict[str, pd.DataFrame],
                pending: list[str]) -> dict:
    close = frames["close"]
    meta = {
        "market": market,
        "tickers": int(close.shape[1]),
        "rows": int(close.shape[0]),
        "first_date": str(close.index.min().date()) if len(close) else None,
        "last_date": str(close.index.max().date()) if len(close) else None,
        "updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "pending": pending,
    }
    _meta_path(market).write_text(json.dumps(meta))
    return meta


# ---------------------------------------------------------------- downloads
def _fetch_batch(tickers: list[str]) -> dict[str, dict[str, pd.Series]]:
    """One yf.download call; returns {ticker: {field: series}} for hits."""
    df = yf.download(tickers, start=DOWNLOAD_START, auto_adjust=True,
                     progress=False, group_by="ticker", threads=True)
    out: dict[str, dict[str, pd.Series]] = {}
    if df is None or df.empty:
        return out
    if not isinstance(df.columns, pd.MultiIndex):      # single-ticker shape
        df = pd.concat({tickers[0]: df}, axis=1)
    for t in tickers:
        if t not in df.columns.get_level_values(0):
            continue
        sub = df[t].dropna(how="all")
        if sub.empty or "Close" not in sub.columns:
            continue
        close = sub["Close"].dropna()
        if close.empty:
            continue
        vol = sub["Volume"] if "Volume" in sub.columns else pd.Series(dtype=float)
        out[t] = {"close": sub["Close"], "open": sub["Open"],
                  "turnover": sub["Close"] * vol}
    return out


def _merge(frames: dict[str, pd.DataFrame],
           staged: dict[str, list[pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    """Fold staged batch results into the wide frames (last write wins)."""
    for field in FIELDS:
        if not staged[field]:
            continue
        merged = pd.concat([frames[field]] + staged[field], axis=1)
        frames[field] = merged.loc[:, ~merged.columns.duplicated(keep="last")]
        staged[field] = []
    return frames


def download_market(market: str, progress=None) -> dict:
    """Download (or resume/refresh) all prices for a market. Returns meta."""
    report = progress or (lambda frac, msg: None)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    meta = _read_meta(market)
    if meta and meta.get("pending") and parquet_path(market).exists():
        pending = list(meta["pending"])
        frames = load_prices(market)
        report(0.0, f"Resuming — {len(pending)} tickers left...")
    else:
        report(0.0, "Fetching ticker list...")
        pending = _ticker_list(market)
        frames = {f: pd.DataFrame() for f in FIELDS}

    batches = [pending[i:i + BATCH_SIZE] for i in range(0, len(pending), BATCH_SIZE)]
    staged: dict[str, list[pd.DataFrame]] = {f: [] for f in FIELDS}
    empty_streak = 0
    for i, batch in enumerate(batches):
        report(i / max(len(batches), 1),
               f"Downloading {i * BATCH_SIZE + 1}–"
               f"{min((i + 1) * BATCH_SIZE, len(pending))} of {len(pending)}...")
        try:
            got = _fetch_batch(batch)
        except Exception:
            time.sleep(30)                      # transient / rate-limit: one retry
            got = _fetch_batch(batch)
        if not got and len(batch) >= 10:
            empty_streak += 1
            if empty_streak >= 3:
                frames = _merge(frames, staged)
                _save_store(market, frames)
                _write_meta(market, frames, pending[i * BATCH_SIZE:])
                raise RuntimeError(
                    "Yahoo returned no data for several batches in a row — "
                    "probably rate-limited (Too Many Requests). Wait a few "
                    "minutes and download again; it resumes where it stopped.")
            time.sleep(COOLDOWN)
        else:
            empty_streak = 0
            time.sleep(RATE_PAUSE)
        for field in FIELDS:
            if got:
                staged[field].append(
                    pd.DataFrame({t: d[field] for t, d in got.items()}))
        if (i + 1) % FLUSH_EVERY == 0:
            frames = _merge(frames, staged)
            _save_store(market, frames)
            _write_meta(market, frames, pending[(i + 1) * BATCH_SIZE:])
    frames = _merge(frames, staged)

    for field in FIELDS:                         # align all fields, sort
        frames[field] = frames[field].sort_index().sort_index(axis=1)
    _save_store(market, frames)

    report(0.99, "Downloading benchmark...")
    try:
        _download_benchmark(market)
    except Exception:
        pass                                     # benchmark refreshes on load too
    return _write_meta(market, frames, [])


# ---------------------------------------------------------------- benchmark
def _download_close(symbol: str, path: Path) -> None:
    df = yf.download(symbol, start=DOWNLOAD_START, auto_adjust=True,
                     progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"Could not download {symbol}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):          # newer yfinance: (field, ticker)
        close = close.iloc[:, 0]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"close": close.dropna()}).to_parquet(path)


def _load_close(symbol: str, path: Path, max_age_days: float) -> pd.Series:
    """Cached close series; refetched from Yahoo when the cache is stale."""
    stale = (not path.exists()
             or time.time() - path.stat().st_mtime > max_age_days * 86400)
    if stale:
        try:
            _download_close(symbol, path)
        except Exception:
            if not path.exists():
                raise
    s = pd.read_parquet(path)["close"]
    s.index = pd.DatetimeIndex(s.index)
    return s.rename(symbol)


def load_benchmark(market: str, max_age_days: float = 1.0) -> pd.Series:
    """The market's primary benchmark (also drives the regime filter)."""
    return _load_close(MARKETS[market].benchmark, _bench_path(market),
                       max_age_days)


def load_symbol(symbol: str, max_age_days: float = 1.0) -> pd.Series:
    """Any single Yahoo symbol (extra benchmarks, FX rates like PLN=X)."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", symbol)
    return _load_close(symbol, DATA_DIR / f"sym_{safe}.parquet", max_age_days)
