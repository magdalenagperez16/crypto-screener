import time
import numpy as np
import pandas as pd
import streamlit as st
import ccxt

st.set_page_config(page_title="Crypto Screener", layout="wide")
st.title("Crypto Screener — Binance Spot")
st.caption("Technical-analysis scanner only. It does not place trades or guarantee outcomes.")

TIMEFRAMES = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h",
              "6h", "8h", "12h", "1d", "3d", "1w", "1M"]

def alma(series, window=9, offset=0.85, sigma=6):
    m = offset * (window - 1)
    s = window / sigma
    weights = np.array([np.exp(-((i - m) ** 2) / (2 * s * s))
                        for i in range(window)])
    weights /= weights.sum()
    return series.rolling(window).apply(lambda x: np.dot(x, weights), raw=True)

def add_indicators(df):
    df = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # MACD 12,26,9
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # RSI 14 (Wilder-style exponential smoothing)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df.loc[(avg_loss == 0) & (avg_gain > 0), "rsi"] = 100
    df.loc[(avg_loss == 0) & (avg_gain == 0), "rsi"] = 50

    # ALMA 9 / offset 0.85 / sigma 6
    df["alma"] = alma(close, 9, 0.85, 6)

    # Heikin Ashi
    ha_close = (df["open"] + high + low + close) / 4
    ha_open = pd.Series(index=df.index, dtype=float)
    ha_open.iloc[0] = (df["open"].iloc[0] + close.iloc[0]) / 2
    for i in range(1, len(df)):
        ha_open.iloc[i] = (ha_open.iloc[i-1] + ha_close.iloc[i-1]) / 2
    df["ha_open"] = ha_open
    df["ha_close"] = ha_close
    df["ha_bull"] = df["ha_close"] > df["ha_open"]

    # ATR 14 for illustrative risk levels
    prev_close = close.shift(1)
    tr = pd.concat([(high-low), (high-prev_close).abs(),
                    (low-prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    return df

def analyze_symbol(exchange, symbol, timeframe, limit=160):
    candles = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    if not candles or len(candles) < 50:
        return None
    df = pd.DataFrame(candles, columns=[
        "timestamp", "open", "high", "low", "close", "volume"
    ])
    # Ignore the currently-forming candle to avoid premature signals.
    df = df.iloc[:-1].reset_index(drop=True)
    if len(df) < 40:
        return None
    df = add_indicators(df)
    last, prev = df.iloc[-1], df.iloc[-2]

    bullish_cross = prev["macd"] <= prev["macd_signal"] and last["macd"] > last["macd_signal"]
    bearish_cross = prev["macd"] >= prev["macd_signal"] and last["macd"] < last["macd_signal"]
    bullish = bool(last["ha_bull"] and last["close"] > last["alma"]
                   and bullish_cross and last["rsi"] > 50)
    bearish = bool((not last["ha_bull"]) and last["close"] < last["alma"]
                   and bearish_cross and last["rsi"] < 50)

    # ATR-based example levels, not trade instructions.
    entry = float(last["close"])
    atr = float(last["atr"]) if pd.notna(last["atr"]) else np.nan
    if bullish and np.isfinite(atr):
        stop = entry - 1.5 * atr
        target1 = entry + 1.5 * (entry - stop)
        target2 = entry + 2.0 * (entry - stop)
        signal = "BULLISH"
    elif bearish and np.isfinite(atr):
        stop = entry + 1.5 * atr
        target1 = entry - 1.5 * (stop - entry)
        target2 = entry - 2.0 * (stop - entry)
        signal = "BEARISH"
    else:
        stop = target1 = target2 = np.nan
        signal = "WATCH"

    return {
        "Pair": symbol,
        "Signal": signal,
        "Price": entry,
        "RSI": float(last["rsi"]),
        "MACD": float(last["macd"]),
        "MACD Signal": float(last["macd_signal"]),
        "ALMA": float(last["alma"]),
        "HA": "Green" if last["ha_bull"] else "Red",
        "Volume": float(last["volume"]),
        "Entry (reference)": entry,
        "Stop Loss (ATR)": stop,
        "Target 1": target1,
        "Target 2": target2,
    }

with st.sidebar:
    st.header("Scanner settings")
    timeframe = st.selectbox("Timeframe", TIMEFRAMES, index=7)
    scan_count = st.slider("Number of top USDT pairs to scan", 10, 100, 30, 5)
    signal_filter = st.selectbox("Show signals", ["All", "BULLISH", "BEARISH", "WATCH"])
    min_quote_volume = st.number_input("Minimum 24h quote volume (USDT)",
                                       min_value=0, value=1_000_000, step=500_000)
    run = st.button("Run screener", type="primary")

@st.cache_resource
def get_exchange():
    return ccxt.binance({"enableRateLimit": True, "timeout": 20000})

if run:
    exchange = get_exchange()
    progress = st.progress(0)
    status = st.empty()
    results = []
    errors = []
    try:
        tickers = exchange.fetch_tickers()
        candidates = []
        for symbol, ticker in tickers.items():
            if not symbol.endswith("/USDT") or ":USDT" in symbol:
                continue
            quote_volume = ticker.get("quoteVolume")
            if quote_volume is None or quote_volume < min_quote_volume:
                continue
            candidates.append((symbol, quote_volume))
        candidates.sort(key=lambda x: x[1], reverse=True)
        candidates = candidates[:scan_count]

        if not candidates:
            st.warning("No pairs match the selected volume filter.")
        else:
            for i, (symbol, _) in enumerate(candidates):
                status.write(f"Scanning {symbol} ({i+1}/{len(candidates)})")
                try:
                    row = analyze_symbol(exchange, symbol, timeframe)
                    if row:
                        results.append(row)
                except Exception as exc:
                    errors.append(f"{symbol}: {str(exc)[:120]}")
                progress.progress((i + 1) / len(candidates))
                time.sleep(exchange.rateLimit / 1000)

        if results:
            out = pd.DataFrame(results)
            if signal_filter != "All":
                out = out[out["Signal"] == signal_filter]
            rank = {"BULLISH": 0, "BEARISH": 1, "WATCH": 2}
            out["_rank"] = out["Signal"].map(rank)
            out = out.sort_values(["_rank", "RSI"], ascending=[True, False]).drop(columns="_rank")
            st.subheader(f"Results — {timeframe}")
            st.dataframe(out, use_container_width=True, hide_index=True)
            st.download_button("Download results as CSV",
                               out.to_csv(index=False).encode("utf-8"),
                               file_name=f"crypto_screener_{timeframe}.csv",
                               mime="text/csv")
            bullish_count = int((out["Signal"] == "BULLISH").sum())
            bearish_count = int((out["Signal"] == "BEARISH").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Pairs displayed", len(out))
            c2.metric("Bullish", bullish_count)
            c3.metric("Bearish", bearish_count)
        else:
            st.info("No results returned. Try a different timeframe or volume threshold.")
        if errors:
            with st.expander(f"Skipped pairs / API errors ({len(errors)})"):
                st.write("\n".join(errors[:30]))
    except Exception as exc:
        st.error(f"Unable to retrieve Binance market data: {exc}")
else:
    st.info("Choose your timeframe and scan size, then click **Run screener**.")
    st.markdown("""
    **Signal checklist**
    - Bullish: green Heikin Ashi + close above ALMA + fresh MACD bullish crossover + RSI above 50.
    - Bearish: red Heikin Ashi + close below ALMA + fresh MACD bearish crossover + RSI below 50.
    - Watch: the complete setup is not present.

    The entry is the last completed candle's close. Stop and targets use an illustrative
    1.5× ATR stop and 1.5R / 2R targets. Adjust and backtest these rules before relying on them.
    """)

st.caption("Data source: Binance public spot market data via CCXT. No API key is required. "
           "This app does not execute orders. Exchange availability and rate limits apply.")
