"""Tests for the alternative-benchmark helpers (FX, deposit, money math)."""
import pandas as pd
import pytest

from src.benchmarks import buy_hold_final, convert_currency, deposit_equity


def test_deposit_equity_compounds_at_annual_rate():
    idx = pd.date_range("2020-01-01", periods=800, freq="D")
    eq = deposit_equity(idx, 0.10)
    assert eq.iloc[0] == 1.0
    # After exactly 730 days: (1.1)^(730/365.25)
    assert eq.iloc[730] == pytest.approx(1.10 ** (730 / 365.25))
    assert eq.is_monotonic_increasing


def test_convert_currency_ffills_fx_onto_series_dates():
    series = pd.Series([10.0, 20.0],
                       index=pd.to_datetime(["2020-01-01", "2020-01-03"]))
    fx = pd.Series([4.0, 4.5],
                   index=pd.to_datetime(["2020-01-01", "2020-01-02"]))
    out = convert_currency(series, fx)
    assert out.iloc[0] == pytest.approx(40.0)   # 10 * 4.0
    assert out.iloc[1] == pytest.approx(90.0)   # 20 * 4.5 (ffilled from Jan 2)


def test_buy_hold_final_fees_and_one_time_tax():
    # 10k doubles: gross 20k; fees 0.1% -> 10 + 20 = 30; gain 9,970;
    # 19% tax -> 1,894.30; final 18,075.70
    final = buy_hold_final(2.0, 10_000, 0.001, 0.0, 0.19)
    assert final == pytest.approx(18_075.70)


def test_buy_hold_final_minimum_fee_and_no_tax_on_loss():
    # Halves: gross 5k; min fee 50 beats 0.1% on both orders -> fees 100;
    # a loss -> no tax; final 4,900
    final = buy_hold_final(0.5, 10_000, 0.001, 50.0, 0.19)
    assert final == pytest.approx(4_900.0)


def test_buy_hold_final_untaxed_account():
    final = buy_hold_final(2.0, 10_000, 0.0, 0.0, None)
    assert final == pytest.approx(20_000.0)
