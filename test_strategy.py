import numpy as np
import pandas as pd
import pytest

from strategy import backtest, monthly_cash_return, performance, regression, trend_signal

DATES = pd.date_range("2000-01-31", periods=60, freq="ME")


def fake_market(seed=0, n=3):
    rng = np.random.default_rng(seed)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.005, 0.04, (60, n)), axis=0)), DATES)
    return prices, pd.Series(0.002, DATES)


def test_signal_is_on_when_rising_and_off_when_falling():
    up_down = pd.DataFrame({"up": 1.01 ** np.arange(60), "down": 0.99 ** np.arange(60)}, DATES)
    signal = trend_signal(up_down, pd.Series(0.0, DATES))
    assert signal["up"].iloc[12:].all() and not signal["down"].any()


def test_future_prices_do_not_change_past_results():
    prices, cash = fake_market()
    changed = prices.copy()
    changed.iloc[40:] *= 5
    before = backtest(prices, cash, trend_signal(prices, cash))["net"]
    after = backtest(changed, cash, trend_signal(changed, cash))["net"]
    pd.testing.assert_series_equal(before.iloc[:40], after.iloc[:40])


def test_always_invested_without_costs_is_the_average_etf_return():
    prices, cash = fake_market()
    always = pd.DataFrame(True, prices.index, prices.columns)
    out = backtest(prices, cash, always, cost=0)["net"].iloc[1:]
    np.testing.assert_allclose(out, prices.pct_change().iloc[1:].mean(axis=1))


def test_never_invested_earns_cash():
    prices, cash = fake_market()
    never = pd.DataFrame(False, prices.index, prices.columns)
    np.testing.assert_allclose(backtest(prices, cash, never)["net"].iloc[1:], 0.002)


def test_switching_one_of_four_etfs_costs_a_quarter_of_turnover():
    prices = pd.DataFrame(100.0, DATES, list("abcd"))
    signal = pd.DataFrame(True, DATES, list("abcd"))
    signal.iloc[10:, 0] = False
    out = backtest(prices, pd.Series(0.0, DATES), signal, cost=0.001)
    assert out["turnover"].iloc[10] == pytest.approx(0.25)
    assert out["net"].iloc[10] == pytest.approx(-0.00025)


def test_cash_return_uses_last_months_yield():
    assert monthly_cash_return(pd.Series([0.12, 0.24, 0.36])).tolist()[1:] == pytest.approx([0.01, 0.02])


def test_drawdown_and_regression_on_known_series():
    r = pd.Series([0.10, -0.50, 0.20])
    assert performance(r, pd.Series(0.0, r.index))["max_drawdown"] == pytest.approx(-0.5)
    rng = np.random.default_rng(0)
    b = pd.Series(rng.normal(0.01, 0.04, 5000))
    fit = regression(0.001 + 0.5 * b + rng.normal(0, 0.001, 5000), b, pd.Series(0.0, b.index))
    assert fit["beta"] == pytest.approx(0.5, abs=0.01) and fit["alpha_annual"] == pytest.approx(0.012, abs=0.001)
