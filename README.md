# Monte Carlo Portfolio Risk Simulator

An interactive web app: pick stocks, decide how much to put in each, and see **20,000 simulated
versions of the next 12 months**, built from 10 years of real market data, with risk explained in
plain English.

**Live app:** <https://rhythm-portfolio-risk.streamlit.app/>

## What it does

1. **Build a portfolio:** tap stocks across 8 categories (or type any Yahoo ticker) and enter a dollar
   amount for each; total investment and weights are computed for you.
2. **Choose a model and run 20,000 simulations**
   - **Historical replay** (stationary block bootstrap): each simulated year stitches together random
     ~5-day blocks of real trading days, with every stock moving together exactly as it did that day,
     so real crashes, fat tails and correlations carry over.
   - **GBM** (correlated Geometric Brownian Motion): drift, volatility and correlation estimated from
     history, then daily log-normal shocks, `dS/S = μ dt + σ dW`.
   - **Compare both:** side by side, showing how much the bell-curve assumption changes the risk picture.
3. **Results**
   - Scenario cards: great year (90th pct), typical (median), bad year (**VaR 95%**), really bad year
     (**Expected Shortfall 95%**)
   - "If you lived the next year 100 times" odds grid and a risk-level gauge
   - Within-year drawdowns ("the bumpy ride")
   - Which holdings drive losses in bad years (component Expected Shortfall)
   - **3D probability landscape** and **3D outcome paths** (rotatable), range-over-time fan chart,
     distribution of ending values
   - Full technical table (VaR/ES 95 & 99, drawdown percentiles), GBM inputs and correlation heatmap

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
python -m pytest -q               # 22 tests (some need internet for Yahoo Finance)
```

## Deploy (Streamlit Community Cloud, free)

1. Push this folder to a GitHub repository.
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app**.
3. Pick the repo, branch `main`, main file `app.py`. Under **Advanced settings** choose **Python 3.12** (Streamlit 1.40 does not run on 3.14, the current default).
4. Click **Deploy**. Every `git push` to `main` redeploys automatically.

## Project layout

```
app.py              Streamlit page: the 3-step flow and results
mcrisk/
  engine.py         bootstrap + GBM simulators (memory-light), metrics, tail contributions
  market.py         10-year price download from Yahoo Finance
  universe.py       stock menu by category
  risk.py           VaR, Expected Shortfall, drawdown
  simulate.py, backtest.py, stress.py, report.py, data.py, __main__.py
                    command-line risk engine: Normal/Student-t/bootstrap models, rolling VaR
                    backtest (Kupiec, Christoffersen, Basel zones), stress tests, PNG/Markdown report
webui/
  theme.py          dark theme CSS + Plotly template
  charts.py         2D and 3D Plotly figures
  cards.py          plain-language scenario cards, odds grid, drawdown story
tests/              unit tests (analytic VaR/ES, GBM vs log-normal theory, correlation) + app smoke tests
```

The command-line engine still works: `python -m mcrisk` writes a backtested risk report to `reports/`.

## Limitations

- Both models learn from the last 10 years only. If that decade was unusually good for your picks, the
  typical outcome looks optimistic; the downside numbers are the more reliable guide.
- Buy-and-hold, no rebalancing, dividends reinvested (adjusted prices), no taxes or fees.
- Educational tool, not investment advice. Data from Yahoo Finance via `yfinance`.
