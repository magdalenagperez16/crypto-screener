import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import date, timedelta

st.set_page_config(page_title="Crypto & Stock Monitor", page_icon="📈", layout="wide")

st.title("📈 Crypto & Stock Monitor")
st.caption("A personal market dashboard for crypto and equities. Market data is supplied by Yahoo Finance and may be delayed.")

DEFAULT_WATCHLIST = ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "AAPL", "NVDA", "TSLA", "SPY"]

def fetch_history(symbol, period, interval):
    try:
        data = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
        if data is None or data.empty:
            return pd.DataFrame()
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        return data.dropna()
    except Exception:
        return pd.DataFrame()

def rsi(series, length=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/length, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def ema(series, length):
    return series.ewm(span=length, adjust=False).mean()

def alma(series, length=9, offset=0.85, sigma=6):
    m = offset * (length - 1)
    s = length / sigma
    weights = np.exp(-((np.arange(length) - m) ** 2) / (2 * s * s))
    weights /= weights.sum()
    return series.rolling(length).apply(lambda x: np.dot(x, weights), raw=True)

def add_indicators(df):
    df = df.copy()
    close = df["Close"]
    df["RSI"] = rsi(close)
    df["MACD"] = ema(close, 12) - ema(close, 26)
    df["MACD_signal"] = ema(df["MACD"], 9)
    df["ALMA"] = alma(close)
    df["HA_Close"] = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4
    ha_open = np.zeros(len(df))
    if len(df):
        ha_open[0] = (df["Open"].iloc[0] + df["Close"].iloc[0]) / 2
        for i in range(1, len(df)):
            ha_open[i] = (ha_open[i-1] + df["HA_Close"].iloc[i-1]) / 2
    df["HA_Open"] = ha_open
    df["HA_High"] = pd.concat([df["High"], df["HA_Open"], df["HA_Close"]], axis=1).max(axis=1)
    df["HA_Low"] = pd.concat([df["Low"], df["HA_Open"], df["HA_Close"]], axis=1).min(axis=1)
    return df

with st.sidebar:
    st.header("⚙️ Dashboard settings")
    symbols_text = st.text_area(
        "Watchlist symbols (comma-separated)",
        value=", ".join(DEFAULT_WATCHLIST),
        help="Crypto examples: BTC-USD, ETH-USD, SOL-USD. US stocks: AAPL, MSFT, NVDA. Philippine tickers may not all be supported."
    )
    symbols = list(dict.fromkeys(s.strip().upper() for s in symbols_text.split(",") if s.strip()))
    period = st.selectbox("Chart history", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=2)
    interval_options = ["1d", "1h", "30m", "15m", "5m"]
    interval = st.selectbox("Chart interval", interval_options, index=0)
    selected = st.selectbox("Selected asset", symbols if symbols else DEFAULT_WATCHLIST)
    chart_style = st.radio("Chart type", ["Candlestick", "Heikin Ashi"], horizontal=True)
    st.caption("Intraday history/interval availability depends on Yahoo Finance limits.")

tabs = st.tabs(["Market overview", "Asset analysis", "Portfolio tracker"])

with tabs[0]:
    st.subheader("Watchlist")
    if not symbols:
        st.info("Add at least one ticker in the sidebar.")
    else:
        rows = []
        progress = st.progress(0)
        for i, symbol in enumerate(symbols):
            hist = fetch_history(symbol, "5d", "1d")
            if not hist.empty and len(hist) >= 1:
                last = float(hist["Close"].iloc[-1])
                prev = float(hist["Close"].iloc[-2]) if len(hist) > 1 else last
                change = ((last - prev) / prev * 100) if prev else 0
                rows.append({"Symbol": symbol, "Last price": last, "Daily change": change})
            else:
                rows.append({"Symbol": symbol, "Last price": np.nan, "Daily change": np.nan})
            progress.progress((i + 1) / len(symbols))
        progress.empty()
        overview = pd.DataFrame(rows)
        st.dataframe(
            overview.style.format({"Last price": "{:,.4f}", "Daily change": "{:+.2f}%"}),
            use_container_width=True,
            hide_index=True
        )
        st.caption("Quotes are indicative and may be delayed. Verify prices with your broker/exchange before trading.")

with tabs[1]:
    st.subheader(f"Technical analysis: {selected}")
    raw = fetch_history(selected, period, interval)
    if raw.empty:
        st.warning("No data returned for this ticker and interval. Try another symbol, a longer interval, or a shorter history.")
    else:
        data = add_indicators(raw)
        latest = data.iloc[-1]
        prev_close = float(data["Close"].iloc[-2]) if len(data) > 1 else float(latest["Close"])
        change_pct = (float(latest["Close"]) / prev_close - 1) * 100 if prev_close else 0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Latest close", f"{float(latest['Close']):,.4f}", f"{change_pct:+.2f}%")
        c2.metric("RSI (14)", f"{float(latest['RSI']):.1f}" if pd.notna(latest["RSI"]) else "N/A")
        c3.metric("MACD", f"{float(latest['MACD']):.4f}" if pd.notna(latest["MACD"]) else "N/A")
        c4.metric("ALMA (9)", f"{float(latest['ALMA']):,.4f}" if pd.notna(latest["ALMA"]) else "N/A")

        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                            row_heights=[0.60, 0.20, 0.20],
                            subplot_titles=("Price", "MACD", "RSI"))
        if chart_style == "Candlestick":
            fig.add_trace(go.Candlestick(x=data.index, open=data["Open"], high=data["High"],
                                         low=data["Low"], close=data["Close"], name="Price"), row=1, col=1)
        else:
            fig.add_trace(go.Candlestick(x=data.index, open=data["HA_Open"], high=data["HA_High"],
                                         low=data["HA_Low"], close=data["HA_Close"], name="Heikin Ashi"), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data["ALMA"], name="ALMA 9", line=dict(width=1.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data["MACD"], name="MACD", line=dict(width=1.3)), row=2, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data["MACD_signal"], name="Signal", line=dict(width=1.3)), row=2, col=1)
        fig.add_hline(y=0, line_dash="dot", row=2, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data["RSI"], name="RSI", line=dict(width=1.3)), row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", row=3, col=1)
        fig.update_layout(height=820, xaxis_rangeslider_visible=False, legend_orientation="h",
                          margin=dict(l=10, r=10, t=50, b=10))
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="MACD", row=2, col=1)
        fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
        st.plotly_chart(fig, use_container_width=True)

        macd_state = "Bullish" if latest["MACD"] > latest["MACD_signal"] else "Bearish"
        rsi_value = latest["RSI"]
        rsi_state = "Overbought zone" if rsi_value >= 70 else ("Oversold zone" if rsi_value <= 30 else "Neutral zone")
        alma_state = "Above ALMA" if latest["Close"] > latest["ALMA"] else "Below ALMA"
        st.markdown("**Indicator snapshot**")
        st.write(f"- MACD: **{macd_state}** (MACD versus signal line)")
        st.write(f"- RSI: **{rsi_state}**")
        st.write(f"- Price: **{alma_state}**")
        st.caption("These are indicator readings, not guaranteed buy/sell signals. Confirm with your own strategy and risk controls.")

with tabs[2]:
    st.subheader("Portfolio tracker")
    st.write("Enter your holdings manually. Values are calculated using the latest available quote.")
    if "holdings" not in st.session_state:
        st.session_state.holdings = pd.DataFrame([
            {"Symbol": "BTC-USD", "Quantity": 0.0, "Average cost": 0.0},
            {"Symbol": "ETH-USD", "Quantity": 0.0, "Average cost": 0.0},
        ])
    edited = st.data_editor(st.session_state.holdings, num_rows="dynamic", use_container_width=True,
                            column_config={
                                "Symbol": st.column_config.TextColumn("Symbol"),
                                "Quantity": st.column_config.NumberColumn("Quantity", min_value=0.0, step=0.001),
                                "Average cost": st.column_config.NumberColumn("Average cost", min_value=0.0, step=0.01)
                            })
    st.session_state.holdings = edited
    if st.button("Refresh portfolio values"):
        st.rerun()
    portfolio_rows = []
    for _, holding in edited.iterrows():
        symbol = str(holding["Symbol"]).strip().upper()
        qty = float(holding["Quantity"]) if pd.notna(holding["Quantity"]) else 0.0
        cost = float(holding["Average cost"]) if pd.notna(holding["Average cost"]) else 0.0
        quote = fetch_history(symbol, "5d", "1d")
        if quote.empty:
            price = np.nan
        else:
            price = float(quote["Close"].iloc[-1])
        value = price * qty if pd.notna(price) else np.nan
        pnl = (price - cost) * qty if pd.notna(price) else np.nan
        portfolio_rows.append({"Symbol": symbol, "Quantity": qty, "Avg. cost": cost,
                               "Latest price": price, "Market value": value, "Unrealized P/L": pnl})
    if portfolio_rows:
        pf = pd.DataFrame(portfolio_rows)
        st.dataframe(pf.style.format({
            "Quantity": "{:,.6f}", "Avg. cost": "{:,.4f}", "Latest price": "{:,.4f}",
            "Market value": "{:,.2f}", "Unrealized P/L": "{:+,.2f}"
        }), use_container_width=True, hide_index=True)
        total_value = pf["Market value"].sum(min_count=1)
        total_pnl = pf["Unrealized P/L"].sum(min_count=1)
        a, b = st.columns(2)
        a.metric("Total market value", f"{total_value:,.2f}" if pd.notna(total_value) else "N/A")
        b.metric("Unrealized P/L", f"{total_pnl:+,.2f}" if pd.notna(total_pnl) else "N/A")

st.divider()
st.caption("Educational monitoring tool only. It does not execute trades, connect to your exchange account, or provide financial advice. Never enter exchange API keys or passwords in this app.")
