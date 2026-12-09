import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

# =========================================================
# 12–1 Momentum Factor Backtest (Monthly, Equal-Weighted)
# =========================================================
#
# What this does:
# - Downloads daily adjusted close prices using yfinance
# - Resamples to month-end prices and computes monthly returns
# - Computes 12–1 momentum at each month-end:
#     - Lookback: prior 12 months
#     - Skip: most recent 1 month (to avoid short-term reversal effects)
# - Forms an equal-weighted portfolio of the Top N stocks by momentum
# - Holds the portfolio for the NEXT month (no look-ahead bias)
# - Estimates turnover and applies a simple transaction cost model
# - Benchmarks performance against SPY
#
# Outputs:
# - Annualized return, annualized volatility, Sharpe ratio, max drawdown
# - Turnover and estimated cost drag
# - Cumulative return chart (growth of $1)
# - Last rebalance snapshot (top momentum names)
# =========================================================

# -------------------------
# Parameters
# -------------------------
start_date = "2020-01-01"
end_date   = "2025-01-01"   # NOTE: end is non-inclusive in yfinance

tickers = [
    "AAPL","MSFT","AMZN","GOOGL","META",
    "NVDA","TSLA","JPM","BAC","XOM",
    "JNJ","PG","KO","PEP","WMT",
    "COST","HD","DIS","NFLX","INTC"
]

# Portfolio size: top 20% by momentum (minimum 1)
top_n = max(1, int(len(tickers) * 0.2))

# Transaction cost model:
# - cost_bps is charged per 1.0 turnover (e.g., turnover=0.5 -> cost=0.5 * cost_rate)
cost_bps = 10
cost_rate = cost_bps / 10000

print("Universe size:", len(tickers))
print("Top N selected each rebalance:", top_n)
print("Transaction cost assumption:", cost_bps, "bps per 1.0 turnover")

# =========================================================
# 1) Download Data & Build Monthly Returns
# =========================================================
# yfinance returns a multi-index column DataFrame; "Close" is used here
data = yf.download(tickers, start=start_date, end=end_date, progress=False)
prices_daily = data["Close"]

# Convert daily prices to month-end prices
monthly_prices = prices_daily.resample("ME").last()

# Compute monthly simple returns
monthly_returns = monthly_prices.pct_change()

# Realized performance uses NEXT-month returns (t -> t+1)
# This ensures portfolio decisions at month-end t are evaluated using month t+1 returns
monthly_returns_next = monthly_returns.shift(-1)

print("\nMonthly prices shape:", monthly_prices.shape)
print("Monthly returns shape:", monthly_returns.shape)

# =========================================================
# 2) Feature Engineering: 12–1 Momentum
# =========================================================
# 12–1 momentum at month-end t uses returns from (t-12 ... t-2), excluding (t-1)
# Implementation:
# - shift(1): removes the most recent month return from the lookback window
# - rolling(11): multiplies the remaining 11 months of (1 + return)
momentum_12_1 = (1 + monthly_returns).shift(1).rolling(11).apply(np.prod, raw=True) - 1

# =========================================================
# 3) Portfolio Construction & Backtest (No Look-Ahead)
# =========================================================
selected_assets_by_month = []
gross_returns = []

for dt in monthly_returns.index:
    # Ranking signal available at month-end dt
    mom_row = momentum_12_1.loc[dt].dropna()

    # Realized returns are next month returns (dt -> dt+1)
    ret_next_row = monthly_returns_next.loc[dt]

    # Skip early months where momentum cannot be computed (NaNs)
    # Also skip if next-month returns are missing
    if len(mom_row) < top_n or ret_next_row.isna().all():
        selected_assets_by_month.append(set())
        gross_returns.append(np.nan)
        continue

    # Select Top N assets by momentum
    top_assets = mom_row.sort_values(ascending=False).head(top_n).index
    selected_assets_by_month.append(set(top_assets))

    # Equal-weighted next-month return of selected assets
    gross_ret = ret_next_row[list(top_assets)].mean()
    gross_returns.append(gross_ret)

# Convert to a time series and drop initial NaN periods
gross_returns = pd.Series(gross_returns, index=monthly_returns.index, name="gross_ret").dropna()

# =========================================================
# 4) Turnover & Net Returns (Cost Adjustment)
# =========================================================
# Turnover approximation:
# - For two consecutive monthly portfolios, compute overlap ratio
# - turnover = 1 - overlap/top_n
# - Net return = Gross return - (cost_rate * turnover)
turnover_list = []
prev_set = None

# Map each month to its selected asset set
sel_map = {d: s for d, s in zip(monthly_returns.index, selected_assets_by_month)}

for dt in gross_returns.index:
    curr_set = sel_map.get(dt, set())

    # First valid month or missing portfolio -> assume zero cost
    if prev_set is None or len(curr_set) == 0 or len(prev_set) == 0:
        turnover_list.append(0.0)
    else:
        overlap = len(curr_set.intersection(prev_set))
        turnover_list.append(1 - overlap / top_n)

    prev_set = curr_set

turnover = pd.Series(turnover_list, index=gross_returns.index, name="turnover")
net_returns = (gross_returns - cost_rate * turnover).rename("net_ret")

# =========================================================
# 5) Benchmark: SPY (Aligned to Next-Month Returns)
# =========================================================
spy = yf.download("SPY", start=start_date, end=end_date, progress=False, auto_adjust=True)["Close"].squeeze()
spy_monthly = spy.resample("ME").last()
spy_returns = spy_monthly.pct_change().shift(-1).rename("spy_ret")


# Align everything to common dates
aligned_ret = pd.concat([gross_returns, net_returns, spy_returns], axis=1, join="inner").dropna()
aligned_ret.columns = ["gross_ret", "net_ret", "spy_ret"]

# =========================================================
# 6) Performance Metrics
# =========================================================
def performance_metrics(r: pd.Series) -> dict:
    """Compute annualized return/vol, Sharpe, and max drawdown from monthly returns."""
    ann_ret = r.mean() * 12
    ann_vol = r.std() * np.sqrt(12)
    sharpe = ann_ret / ann_vol if ann_vol != 0 else np.nan

    cum = (1 + r).cumprod()
    dd = cum / cum.cummax() - 1
    mdd = dd.min()

    return {
        "Annual Return": ann_ret,
        "Annual Vol": ann_vol,
        "Sharpe": sharpe,
        "Max Drawdown": mdd
    }

metrics_df = pd.DataFrame(
    [
        performance_metrics(aligned_ret["gross_ret"]),
        performance_metrics(aligned_ret["net_ret"]),
        performance_metrics(aligned_ret["spy_ret"])
    ],
    index=["Momentum (Gross)", "Momentum (Net)", "SPY"]
)

# Pretty-print formatting
pretty = metrics_df.copy()
pretty["Annual Return"] = pretty["Annual Return"].map(lambda x: f"{x:.2%}")
pretty["Annual Vol"]    = pretty["Annual Vol"].map(lambda x: f"{x:.2%}")
pretty["Sharpe"]        = pretty["Sharpe"].map(lambda x: f"{x:.2f}")
pretty["Max Drawdown"]  = pretty["Max Drawdown"].map(lambda x: f"{x:.2%}")

print("\n===== Performance Summary (Aligned Period) =====")
print(pretty)

# Turnover and cost diagnostics
avg_turnover = turnover.loc[aligned_ret.index].mean()
avg_cost_drag_monthly = (cost_rate * turnover.loc[aligned_ret.index]).mean()
annual_cost_drag = (aligned_ret["gross_ret"] - aligned_ret["net_ret"]).mean() * 12

print("\n===== Turnover & Cost Summary =====")
print("Average monthly turnover:", f"{avg_turnover:.2%}")
print("Average monthly cost drag:", f"{avg_cost_drag_monthly:.4%}", f"(using {cost_bps} bps)")
print("Approx. annualized cost drag:", f"{annual_cost_drag:.2%}")

# =========================================================
# 7) Plot Cumulative Returns (Growth of $1)
# =========================================================
aligned_cum = (1 + aligned_ret).cumprod()

plt.figure(figsize=(10, 6))
plt.plot(aligned_cum["gross_ret"], label="Momentum (Gross)")
plt.plot(aligned_cum["net_ret"], label="Momentum (Net)", linestyle="--")
plt.plot(aligned_cum["spy_ret"], label="SPY (Benchmark)", linestyle=":")
plt.title("Cumulative Returns: 12–1 Momentum (Gross/Net) vs SPY")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.legend()
plt.grid(True)
plt.show()

# =========================================================
# 8) Last Rebalance Snapshot (For Reporting / Discussion)
# =========================================================
# Provides a quick view of which names have the strongest momentum signal
# on the last aligned month (useful for README or interview discussion).
last_date = aligned_ret.index[-1]

snapshot = pd.DataFrame({
    "mom_12_1": momentum_12_1.loc[last_date],
    "next_month_ret": monthly_returns_next.loc[last_date]
}).dropna().sort_values("mom_12_1", ascending=False)

print("\nLast rebalance month:", last_date.date())
print("Top 10 momentum names:\n", snapshot.head(10))
