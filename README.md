# Cash Countdown: Biotech Cash Runway Monitor

Which US biotechs are about to run out of cash and will have to raise money?

Most small biotechs have no income and fund years of clinical trials by selling new shares. When cash runs low they usually sell more, which dilutes existing shareholders and tends to push the share price down. This project estimates each company's **cash runway** (months of cash left) from its official SEC filings and uses machine learning to predict its **chance of raising money in the next 6 months**.

**Live website:** https://cash-countdown-safia.streamlit.app (updates itself every week)

## What the website shows
- **Watchlist (XBI index):** the companies in the SPDR S&P Biotech ETF, with months of cash left, monthly burn, share-count change, the model's chance of raising, and simple risk groups.
- **All US biotechs:** a searchable list of about 650 companies.
- **Company detail** (click any company): cash, months of cash left and shares outstanding, quarter by quarter, going back as far as 2015.

## Results (test period 2023 to 2026, never used for training)

| Model | ROC-AUC | Balanced accuracy |
|---|---|---|
| Baseline (months of cash only) | 0.701 | 0.646 |
| LASSO logistic regression | 0.735 | 0.665 |
| Random forest | **0.744** | **0.672** |

**Portfolio test:** each quarter, companies were sorted into five groups by the random forest's probability of raising and held for 3 months. $1 in the riskiest 20% fell to **$0.37**; $1 in the safest 20% grew to **$2.08**, in line with the XBI index ($2.09). No trading costs are included. See `results/portfolio_summary.json`.

## How it works

| Step | Script | What it does |
|---|---|---|
| 1 | `fetch_data.py` | Today's numbers for the watchlist (`tickers.csv`): cash + investments, monthly burn, runway and share-count change from the SEC XBRL API, plus share prices from Yahoo Finance |
| 2 | `model.py` | K-Means groups and a simple 0-100 risk score for the watchlist |
| 3 | `get_universe.py` | Lists every company the SEC classifies as pharmaceutical or biological products (SIC 2834 / 2836) since 2014, including ones later acquired or delisted, to avoid survivorship bias |
| 4 | `build_history.py` | One row per company per quarter since 2015, using only filings already published on that date (no look-ahead), plus the label: did the share count rise more than 10% in the next 6 months? |
| 5 | `train_model.py` | Trains and compares the three models with a time-based split (train 2015 to mid-2021, choose settings on H1 2022, test 2023 to 2026, with 6-month gaps so labels never overlap) and scores every company today |
| 6 | `extend_history.py` | History and a probability for the 14 watchlist companies filed under other SEC industry codes (not used for training or testing) |
| 7 | `portfolio_test.py` | Checks whether the model's warning shows up in later share prices |
| | `app.py` | The Streamlit website |

GitHub Actions: `.github/workflows/update.yml` re-runs steps 1, 2 and 6 every Monday and commits the new data; `portfolio.yml` runs the portfolio test on demand.

## Data quality
SEC data is messy: companies label the same number in different ways, stop reporting some figures, or file typos. The code handles, among others: investments reported under different labels or counted twice, share counts that stop being reported, reverse stock splits, pre-IPO share counts, and values off by a factor of 1,000. Every quarter of every company was checked for jumps and crashes, and the unusual cases were compared with the filings.

## Limitations
- Debt is ignored, so companies with large loans look safer than they are (about 1 in 8 companies owe more than they hold in cash).
- Large partner payments make the 12-month burn look artificially low.
- After a reverse merger, the history before the merger belongs to the old listed company.
- The label counts shares issued for acquisitions as fundraises and misses raises through debt.
- The portfolio test ignores trading costs and companies that were later delisted or bought out.

## Run it locally
```
pip install -r requirements.txt
echo "Your Name your@email.com" > sec_user_agent.txt   # the SEC asks scripts to identify themselves
python fetch_data.py
python model.py
python extend_history.py
streamlit run app.py
```
Rebuilding the full history (`get_universe.py`, `build_history.py`, `train_model.py`) downloads data for about 1,200 companies and takes a while; the results are already saved in `data/` and `results/`.

## Project structure
```
app.py                  the website
fetch_data.py ...       the pipeline scripts above
tickers.csv             watchlist tickers (from data/holdings-daily-us-en-xbi.xlsx)
data/                   generated data (data/raw/ is a local download cache, not uploaded)
results/                model results, signal importance, portfolio test
.github/workflows/      weekly update and portfolio test
```

Data: SEC EDGAR (company facts API) and Yahoo Finance (via yfinance). The code was written with the help of Claude (Anthropic), as described in the project report.

Educational project for the Machine Learning with Python module. Not investment advice.
