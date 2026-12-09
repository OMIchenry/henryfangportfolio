# Henry Fang · Finance Portfolio

**[Play it live → omichenry.github.io/henryfangportfolio](https://omichenry.github.io/henryfangportfolio/)**

[![A low-poly island with Henry's character and his name in toy blocks](preview.png)](https://omichenry.github.io/henryfangportfolio/)

I'm a Financial Analysis and Risk Management student at the University of Waterloo, and I want to become a portfolio manager and build ETFs. Instead of a normal one-page site, my portfolio is a small 3D world. Walk around as me, sail between islands, and open each project where it stands.

Short on time? Click **Quick view** on the site to read everything on one page.

## Projects

| Project | What I did | Result | Files |
|---|---|---|---|
| **AMD valuation** | Five-year DCF in Excel with bear, base and bull cases, a revenue forecast by segment, and a WACC from CAPM | $47 to $184 a share, against a $404 price (November 2026) | [Excel model](files/AMD_DCF_Model_Henry_Fang.xlsx) |
| **Momentum backtest** | Python test of a monthly 12-1 momentum strategy on 20 large US stocks, Feb 2021 to Dec 2024 | 26.2% a year after costs, Sharpe 0.99, against 14.1% and 0.72 for SPY | [Python code](files/momentum_backtest.py) |
| **Stock picks** | A five-ratio stock screen, plus one value pick (Comcast) and one growth pick (NVIDIA) | Written November 18, 2026 | [Report (PDF)](files/Stock_Report_Henry_Fang.pdf) |
| **HFETF, my first ETF** | Rules-based Canadian dividend portfolio: safe, fairly priced payers with no sector above 25%. Version 1 failed every test and was replaced; version 2 is frozen. | 12.4% a year in a 2013–2026 backtest vs 10.8% for XIC; yield 2.7%, short of its 3.5% target | [Fact sheet (PDF)](files/HFETF_Fact_Sheet_Henry_Fang.pdf) |

**What I'd challenge in my own work**

- **AMD:** the 13% discount rate lasts forever, and growth drops sharply to 3% after 2030. Both make the value lower.
- **HFETF:** it missed its income target, trails VDY since 2019, and the backtest uses today's index members.
- **Momentum:** I picked stocks that are large today. Holding all 20 already returned 18.7% a year, and most of momentum's lead over that came in 2024.

These are student projects, not investment advice.

## Run the momentum backtest

```bash
pip install yfinance pandas numpy matplotlib
python files/momentum_backtest.py
```

It prints the results table, then saves `momentum_results.csv` and `momentum_chart.png`. Your numbers may differ slightly as Yahoo Finance updates its data.

## How the site is built

- One self-contained `index.html`, with no build step
- 3D world drawn with [three.js](https://threejs.org/) r128
- Works with a keyboard, or with touch controls on a phone
- Hosted free on GitHub Pages

## Contact

- Email: [h52fang@uwaterloo.ca](mailto:h52fang@uwaterloo.ca)
- LinkedIn: [linkedin.com/in/henryfang666](https://www.linkedin.com/in/henryfang666/)
- [Résumé (PDF)](files/Henry_Fang_Resume.pdf)
