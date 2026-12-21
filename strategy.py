"""A monthly trend rule: hold an ETF while its trailing return beats cash, otherwise hold cash.

Prices are month-end closes with dividends reinvested, one column per ETF.
`cash` is the return earned on T-bills in each month.
"""
import numpy as np
import pandas as pd


def monthly_cash_return(bill_yield):
    """Return earned over each month: last month-end's annual yield divided by 12."""
    return (bill_yield / 12).shift(1)


def trend_signal(prices, cash, lookback=12):
    """True where the ETF's return over the last `lookback` months is above the return on cash."""
    etf = prices / prices.shift(lookback) - 1
    bills = (1 + cash).rolling(lookback).apply(np.prod, raw=True) - 1
    return etf.gt(bills, axis=0)


def backtest(prices, cash, signal, cost=0.0005):
    """Split the money equally across the ETFs; each slice is in its ETF or in cash.

    The signal known at the end of month t earns the return of month t + 1.
    `cost` is paid on every dollar bought or sold.
    """
    n = prices.shape[1]
    returns = prices.pct_change()
    weights = signal.astype(float) / n
    held = weights.shift(1)                         # decided last month-end, held through this month
    gross = (held * returns).sum(axis=1) + (1 - held.sum(axis=1)) * cash

    drifted = held * (1 + returns)                  # what the weights have become by this month-end
    drifted = drifted.div(1 + gross, axis=0)
    turnover = (weights - drifted).abs().sum(axis=1)
    return pd.DataFrame({"net": gross - cost * turnover, "gross": gross,
                         "turnover": turnover, "invested": held.sum(axis=1)})


def performance(returns, cash):
    """Annualized summary of a monthly return series."""
    wealth = (1 + returns).cumprod()
    excess = returns - cash
    peak = np.maximum(wealth.cummax(), 1.0)
    return {
        "cagr": wealth.iloc[-1] ** (12 / len(returns)) - 1,
        "volatility": returns.std() * np.sqrt(12),
        "sharpe": excess.mean() / excess.std() * np.sqrt(12),
        "max_drawdown": (wealth / peak - 1).min(),
    }


def regression(strategy, benchmark, cash):
    """OLS of strategy excess return on benchmark excess return: r_s = alpha + beta r_b + error."""
    y, x = (strategy - cash).to_numpy(), (benchmark - cash).to_numpy()
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    s2 = resid @ resid / (len(y) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return {"alpha_annual": 12 * coef[0], "alpha_t": coef[0] / se[0], "beta": coef[1],
            "r_squared": 1 - resid.var() / y.var()}
