# Cash Countdown: Biotech Cash Runway Monitor

Which US biotechs are about to run out of cash and need to raise money?
This website estimates each company's cash runway (months of cash left) from its SEC filings, scores its fundraising risk, and updates itself every week.

**Live website:** <add your Streamlit link here>

## How it works
1. `fetch_data.py` downloads each company's financial statements from the SEC (XBRL API) and share prices from Yahoo Finance, and calculates cash, monthly burn and runway.
2. `model.py` groups similar companies (K-Means) and computes a risk score.
3. `app.py` is the Streamlit website.
4. `.github/workflows/update.yml` re-runs steps 1–2 every Monday and commits the new data.

## Run it locally
```
pip install -r requirements.txt
echo "Your Name your@email.com" > sec_user_agent.txt   # the SEC asks scripts to identify themselves
python fetch_data.py
python model.py
streamlit run app.py
```

Data: SEC EDGAR (company facts API), Yahoo Finance via yfinance.
Educational project for the Machine Learning with Python module. Not investment advice.
