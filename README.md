# Crypto & Stock Monitor

A Streamlit dashboard for monitoring crypto and stock tickers using Yahoo Finance data.

## Run locally
1. Install Python 3.10 or newer.
2. In a terminal, run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Open the local URL shown by Streamlit.

## Deploy online
1. Create a GitHub repository.
2. Upload `app.py` and `requirements.txt`.
3. In Streamlit Community Cloud, choose **Deploy an app**, connect GitHub, and select `app.py`.

## Notes
- Data availability and delay depend on Yahoo Finance.
- This starter app does not place trades or connect to exchange accounts.
- Do not add exchange API secrets to this app.
