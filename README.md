# Cash Countdown: Biotech Cash Runway Monitor

Which US biotechs are about to run out of cash and need to raise money?
This website estimates each company's cash runway (months of cash left) from its SEC filings, scores its fundraising risk, and updates itself every week.

**Live website:** https://cash-countdown-safia.streamlit.app

## How it works
1. `fetch_data.py` downloads each company's financial statements from the SEC (XBRL API) and share prices from Yahoo Finance, and calculates cash, monthly burn and runway.
2. `model.py` groups similar companies (K-Means) and computes a risk score.
3. `extend_history.py` adds the quarterly history and a model probability for the 14 watchlist companies filed under other SEC industry codes (they are not used for training or testing).
4. `app.py` is the Streamlit website.
5. `.github/workflows/update.yml` re-runs steps 1–3 every Monday and commits the new data.

## Run it locally
```
pip install -r requirements.txt
echo "Your Name your@email.com" > sec_user_agent.txt   # the SEC asks scripts to identify themselves
python fetch_data.py
python model.py
python extend_history.py
streamlit run app.py
```

Data: SEC EDGAR (company facts API), Yahoo Finance via yfinance.
Educational project for the Machine Learning with Python module. Not investment advice.
