"""Run the backtest in the README. Writes results.json and the figures.

Prices come from Yahoo Finance on the first run and are cached in data/.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotstyle import AXIS, BLUE, ORANGE, save, title
from strategy import backtest, monthly_cash_return, performance, regression, trend_signal

HERE = Path(__file__).parent
ETFS = {"SPY": "US stocks", "EFA": "Developed-market stocks", "EEM": "Emerging-market stocks", "VNQ": "US real estate",
        "IEF": "7-10 year Treasuries", "TLT": "20+ year Treasuries", "LQD": "Corporate bonds", "GLD": "Gold", "DBC": "Commodities"}
LOOKBACK = 12                                       # months
COST = 0.0005                                       # 5 basis points of value traded
START, END = "2006-01-01", "2026-12-01"             # END is exclusive: the last month is November 2026
PERIODS = {"2007 to 2012": ("2007", "2012"), "2013 to 2019": ("2013", "2019"), "2020 to 2026": ("2020", "2026")}
EPISODES = {"Financial crisis": ("2007-11", "2009-02"), "Covid crash": ("2020-02", "2020-03"), "2022 rate rise": ("2022-01", "2022-12")}


def load_monthly():
    path = HERE / "data" / "daily.csv"
    if not path.exists():
        import yfinance as yf
        close = yf.download([*ETFS, "^IRX"], start=START, end=END, auto_adjust=True, progress=False)["Close"]
        path.parent.mkdir(exist_ok=True)
        close.rename(columns={"^IRX": "TBILL"}).to_csv(path)
    month_end = pd.read_csv(path, index_col=0, parse_dates=True).ffill().resample("ME").last()
    return month_end[list(ETFS)].dropna(), month_end["TBILL"] / 100


def run_pair(prices, cash, lookback, first=None):
    """The trend rule and the buy-and-hold benchmark over the same months, both after costs."""
    trend = backtest(prices, cash, trend_signal(prices, cash, lookback), COST)
    hold = backtest(prices, cash, pd.DataFrame(True, prices.index, prices.columns), COST)
    first = first or prices.index[lookback + 1]     # the first signal needs `lookback` months, and trades a month later
    return trend.loc[first:], hold.loc[first:]


def compare(trend, hold, cash):
    c = cash.loc[trend.index]
    return {"trend": performance(trend["net"], c), "hold": performance(hold["net"], c), **regression(trend["net"], hold["net"], c)}


def same_beta_mix(trend, hold, cash):
    """Buy and hold diluted with T-bills until it has the rule's beta. Same market risk, no timing."""
    c = cash.loc[trend.index]
    beta = regression(trend["net"], hold["net"], c)["beta"]
    return c + beta * (hold["net"] - c)


def fig_growth(trend, hold):
    fig, ax = plt.subplots()
    ax.plot((1 + hold["net"]).cumprod(), color=ORANGE, label="Hold all nine")
    ax.plot((1 + trend["net"]).cumprod(), color=BLUE, label="Trend rule")
    ax.set_yscale("log"); ax.minorticks_off(); ax.set_yticks([1, 1.5, 2, 3, 4], ["$1", "$1.50", "$2", "$3", "$4"])
    ax.set_ylabel("Value of $1 (log scale)"); ax.legend(loc="upper left")
    title(ax, "Slightly less growth, a quarter of the worst loss", "Growth of $1 after costs, dividends reinvested")
    save(fig, "growth")


def fig_drawdown(trend, hold):
    fig, ax = plt.subplots()
    for r, c, name in ((hold, ORANGE, "Hold all nine"), (trend, BLUE, "Trend rule")):
        w = (1 + r["net"]).cumprod()
        ax.plot(100 * (w / np.maximum(w.cummax(), 1) - 1), color=c, label=name)
    ax.axhline(0, color=AXIS, lw=0.8); ax.set_ylabel("Below the previous peak, %"); ax.legend(loc="lower right")
    title(ax, "The rule avoided the deep drawdowns", "Drawdown from the previous month-end peak")
    save(fig, "drawdown")


def fig_invested(trend):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.fill_between(trend.index, 100 * trend["invested"], step="pre", color=BLUE, alpha=0.35, linewidth=0)
    ax.set_ylim(0, 100); ax.set_ylabel("Share invested, %")
    title(ax, "The rule moves to cash in broad selloffs", "Share of the portfolio held in ETFs each month; the rest is in T-bills")
    save(fig, "invested")


if __name__ == "__main__":
    prices, bill = load_monthly()
    cash = monthly_cash_return(bill).loc[prices.index]
    trend, hold = run_pair(prices, cash, LOOKBACK)
    first = trend.index[0]
    mix = same_beta_mix(trend, hold, cash)

    def growth(r, a, b):
        return (1 + r.loc[a:b]).prod() - 1


    results = {
        "months": len(trend), "first": str(first.date()), "last": str(trend.index[-1].date()),
        "main": compare(trend, hold, cash),
        "average_invested": trend["invested"].mean(), "annual_turnover": 12 * trend["turnover"].mean(),
        "annual_cost": 12 * (trend["gross"] - trend["net"]).mean(),
        "cash_cagr": (1 + cash.loc[first:]).prod() ** (12 / len(trend)) - 1,
        "same_beta_mix": performance(same_beta_mix(trend, hold, cash), cash.loc[first:]),
        "periods": {k: compare(trend.loc[a:b], hold.loc[a:b], cash) for k, (a, b) in PERIODS.items()},
        "episodes": {k: {"trend": growth(trend["net"], a, b), "hold": growth(hold["net"], a, b), "mix": growth(mix, a, b)} for k, (a, b) in EPISODES.items()},
        "lookbacks": {n: compare(*run_pair(prices, cash, n, first), cash) for n in (3, 6, 9, 12)},
    }
    fig_growth(trend, hold); fig_drawdown(trend, hold); fig_invested(trend)
    (HERE / "results.json").write_text(json.dumps(results, indent=1, default=float))
    print(json.dumps(results, default=lambda x: round(float(x), 4)))
