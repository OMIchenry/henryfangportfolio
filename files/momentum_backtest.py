"""
12-1 momentum backtest: monthly, equal-weighted, net of trading costs.

At each month-end:
  1. Rank stocks by their return over the past 12 months, skipping the latest month.
  2. Hold the top 20% in equal weights for the NEXT month (no look-ahead).
  3. Charge trading costs on everything bought and everything sold.

Main limitation: the 20 stocks were chosen because they are large today
(survivorship bias). The "All 20 stocks" row shows how much of the result
comes from that list rather than from momentum.

Run:  pip install yfinance pandas numpy matplotlib
      python momentum_backtest.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

# -------------------------
# Parameters
# -------------------------
START_DATE = "2020-01-01"
END_DATE = "2025-01-01"  # not included, so the last month is December 2024

TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META",
    "NVDA", "TSLA", "JPM", "BAC", "XOM",
    "JNJ", "PG", "KO", "PEP", "WMT",
    "COST", "HD", "DIS", "NFLX", "INTC",
]

TOP_N = max(1, int(len(TICKERS) * 0.2))  # top 20%
COST_BPS = 10                            # per $1 traded, on buys AND sells
COST_RATE = COST_BPS / 10_000


# =========================================================
# 1) Data
# =========================================================
def month_end_close(symbols):
    """Month-end prices. auto_adjust=True includes dividends and splits."""
    close = yf.download(symbols, start=START_DATE, end=END_DATE,
                        auto_adjust=True, progress=False)["Close"]
    if isinstance(symbols, str):
        close = close.squeeze()
    return close.resample("ME").last()


prices = month_end_close(TICKERS)
spy = month_end_close("SPY")
tbill = month_end_close("^IRX").reindex(prices.index).ffill()  # 13-week T-bill yield, in %

missing = prices.columns[prices.isna().any()].tolist()
missing += [t for t in TICKERS if t not in prices.columns]
if missing or spy.isna().any() or tbill.isna().any():
    raise SystemExit(f"Price data is incomplete, so results would be wrong. "
                     f"Try again in a minute. Missing stocks: {missing or 'none'}")

returns = prices.pct_change()
spy_returns = spy.pct_change()

# The T-bill yield known at the START of each month is that month's risk-free return
rf = ((1 + tbill / 100) ** (1 / 12) - 1).shift(1)

# =========================================================
# 2) 12-1 momentum signal
# =========================================================
# At month-end t: return from month-end t-12 to month-end t-1.
# That is 11 monthly returns, leaving out the latest month.
momentum = prices.shift(1) / prices.shift(12) - 1

# =========================================================
# 3) Backtest
# =========================================================
dates = prices.index
rows, holdings = [], {}
drifted = pd.Series(0.0, index=prices.columns)  # weights just before rebalancing; starts in cash

for decide, realize in zip(dates[:-1], dates[1:]):
    signal = momentum.loc[decide]
    if signal.isna().any():
        continue  # not enough history yet

    # Choose using information available at "decide"
    top = signal.nlargest(TOP_N).index
    target = pd.Series(0.0, index=prices.columns)
    target[top] = 1 / TOP_N
    holdings[decide] = list(top)

    # Dollars bought + dollars sold, as a share of the portfolio.
    # Using drifted weights also counts trades that reset winners to equal weight.
    traded = (target - drifted).abs().sum()
    cost = COST_RATE * traded

    # Earn the following month's return
    r = returns.loc[realize]
    gross = (target * r).sum()

    rows.append({
        "date": realize,
        "Momentum (gross)": gross,
        "Momentum (net)": (1 - cost) * (1 + gross) - 1,
        "All 20 stocks": r.mean(),
        "SPY": spy_returns.loc[realize],
        "rf": rf.loc[realize],
        "traded": traded,
    })

    drifted = target * (1 + r) / (1 + gross)

results = pd.DataFrame(rows).set_index("date")
STRATEGIES = ["Momentum (gross)", "Momentum (net)", "All 20 stocks", "SPY"]


# =========================================================
# 4) Performance
# =========================================================
def performance(r, rf):
    growth = (1 + r).cumprod()
    peak = growth.cummax().clip(lower=1.0)  # the starting $1 counts as a peak
    excess = r - rf
    return {
        "CAGR": growth.iloc[-1] ** (12 / len(r)) - 1,     # compounded yearly growth
        "Avg return": r.mean() * 12,                      # simple average, for comparison
        "Volatility": r.std() * np.sqrt(12),
        "Sharpe": excess.mean() / excess.std() * np.sqrt(12),
        "Max drawdown": (growth / peak - 1).min(),
    }


summary = pd.DataFrame({s: performance(results[s], results["rf"]) for s in STRATEGIES}).T

pretty = summary.copy().astype(object)
for col in summary.columns:
    fmt = "{:.2f}" if col == "Sharpe" else "{:.1%}"
    pretty[col] = summary[col].map(fmt.format)

print(f"\nPeriod: {results.index[0]:%b %Y} to {results.index[-1]:%b %Y} ({len(results)} months)")
print(f"Holding the top {TOP_N} of {len(TICKERS)} stocks, {COST_BPS} bps per $1 traded\n")
print(pretty.to_string())

cost_drag = summary.loc["Momentum (gross)", "CAGR"] - summary.loc["Momentum (net)", "CAGR"]
print(f"\nAverage traded each month (buys + sells): {results['traded'].mean():.1%}")
print(f"Cost per year: {cost_drag:.2%}")
print(f"Average risk-free rate: {results['rf'].mean() * 12:.2%}")

last = max(holdings)
print(f"\nLast portfolio, chosen {last:%b %d, %Y}: {', '.join(holdings[last])}")

results.to_csv("momentum_results.csv")

# =========================================================
# 5) Chart: growth of $1
# =========================================================
growth = (1 + results[["Momentum (net)", "All 20 stocks", "SPY"]]).cumprod()
start = pd.DataFrame(1.0, index=[dates[dates < growth.index[0]][-1]], columns=growth.columns)
growth = pd.concat([start, growth])

ax = growth.plot(figsize=(10, 6), style=["-", "--", ":"], linewidth=2)
ax.set_title("Growth of $1: 12-1 momentum (after costs)")
ax.set_xlabel("")
ax.set_ylabel("Value of $1 invested")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("momentum_chart.png", dpi=150)
plt.show()
