## NOTE: Set yfinance to the following version to get chart working: "pip install yfinance==0.2.40"

import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import ollama
import tempfile
import base64
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def fetch_stock_data(ticker_symbol, start, end):
    """Fetch OHLCV data from Yahoo Finance with a small fallback path."""
    symbol = ticker_symbol.strip().upper()
    if not symbol:
        raise ValueError("Please enter a stock ticker.")

    download_kwargs = {
        "start": start,
        "end": end,
        "progress": False,
        "threads": False,
        "auto_adjust": False,
    }
    history_kwargs = {
        "start": start,
        "end": end,
        "auto_adjust": False,
    }

    errors = []
    try:
        data = yf.download(symbol, **download_kwargs)
        if data.empty:
            errors.append("Yahoo Finance returned no rows.")
            data = yf.Ticker(symbol).history(**history_kwargs)
            if data.empty:
                errors.append("Yahoo Finance history returned no rows.")
    except Exception as exc:
        errors.append(f"Yahoo Finance: {exc}")
        data = pd.DataFrame()

    if data.empty:
        try:
            data = fetch_yahoo_chart_data(symbol, start, end)
        except Exception as exc:
            errors.append(f"Yahoo chart API: {exc}")

    if data.empty:
        stooq_api_key = st.session_state.get("stooq_api_key")
        if stooq_api_key:
            try:
                data = fetch_stooq_data(symbol, start, end, stooq_api_key)
            except Exception as exc:
                errors.append(f"Stooq: {exc}")

    if data.empty:
        details = " ".join(errors)
        if details:
            details = f" Details: {details}"
        raise ValueError(f"No price data was returned for {symbol}.{details}")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.dropna(subset=["Open", "High", "Low", "Close"])
    if data.empty:
        raise ValueError(f"Only incomplete price rows were returned for {symbol}.")

    return data


def fetch_yahoo_chart_data(symbol, start, end):
    start_ts = int(pd.Timestamp(start).timestamp())
    end_ts = int(pd.Timestamp(end).timestamp())
    params = urlencode({
        "period1": start_ts,
        "period2": end_ts,
        "interval": "1d",
        "events": "history",
    })
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?{params}"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})

    with urlopen(request, timeout=10) as response:
        payload = json.loads(response.read().decode("utf-8"))

    result = payload.get("chart", {}).get("result") or []
    if not result:
        return pd.DataFrame()

    timestamps = result[0].get("timestamp") or []
    quote = (result[0].get("indicators", {}).get("quote") or [{}])[0]
    if not timestamps or not quote:
        return pd.DataFrame()

    data = pd.DataFrame({
        "Open": quote.get("open"),
        "High": quote.get("high"),
        "Low": quote.get("low"),
        "Close": quote.get("close"),
        "Volume": quote.get("volume"),
    }, index=pd.to_datetime(timestamps, unit="s").normalize())

    return data


def fetch_stooq_data(symbol, start, end, api_key):
    stooq_symbol = symbol if "." in symbol else f"{symbol}.US"
    start_text = pd.to_datetime(start).strftime("%Y%m%d")
    end_text = pd.to_datetime(end).strftime("%Y%m%d")
    url = (
        f"https://stooq.com/q/d/l/?s={stooq_symbol.lower()}&d1={start_text}"
        f"&d2={end_text}&i=d&apikey={api_key}"
    )
    data = pd.read_csv(url)

    required_columns = {"Date", "Open", "High", "Low", "Close"}
    if data.empty or not required_columns.issubset(data.columns):
        return pd.DataFrame()

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data = data.dropna(subset=["Date"])
    return data.set_index("Date").sort_index()


def export_chart_image(fig):
    browser_path = find_chrome_for_kaleido()
    if not browser_path:
        raise RuntimeError(
            "Chart image export is unavailable because Chrome/Chromium is not installed."
        )

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmpfile:
        tmpfile_path = tmpfile.name

    try:
        with kaleido_browser_environment(browser_path):
            fig.write_image(tmpfile_path, format="png", engine="kaleido")
        with open(tmpfile_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    except Exception as exc:
        raise RuntimeError(
            "Could not export the chart image. Plotly image export requires Kaleido "
            "and a Chrome/Chromium browser available to Kaleido. "
            f"Detected browser: {browser_path}. Error: {exc}"
        ) from exc
    finally:
        if os.path.exists(tmpfile_path):
            os.remove(tmpfile_path)


def has_chrome_for_kaleido():
    return find_chrome_for_kaleido() is not None


def find_chrome_for_kaleido():
    project_chrome = Path(__file__).resolve().parent / ".plotly-chrome/chrome-linux64/chrome"
    if os.access(project_chrome, os.X_OK):
        return str(project_chrome)

    browser_path = os.environ.get("BROWSER_PATH")
    if browser_path and os.access(browser_path, os.X_OK):
        return browser_path

    for binary in (
        "google-chrome",
        "google-chrome-stable",
        "chrome",
        "chromium",
        "chromium-browser",
    ):
        browser_path = shutil.which(binary)
        if browser_path:
            return browser_path

    for browser_path in (
        "/usr/bin/google-chrome-stable",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/snap/bin/chromium",
    ):
        if os.access(browser_path, os.X_OK):
            return browser_path

    return None


@contextmanager
def kaleido_browser_environment(browser_path):
    original_browser_path = os.environ.get("BROWSER_PATH")
    original_home = os.environ.get("HOME")
    temp_home = None

    os.environ["BROWSER_PATH"] = browser_path

    try:
        home = Path.home()
    except RuntimeError:
        home = None

    if "/snap/" in browser_path and (not home or not os.access(home, os.W_OK)):
        temp_home = tempfile.TemporaryDirectory(prefix="kaleido-home-", dir="/tmp")
        os.environ["HOME"] = temp_home.name

    try:
        yield
    finally:
        if original_browser_path is None:
            os.environ.pop("BROWSER_PATH", None)
        else:
            os.environ["BROWSER_PATH"] = original_browser_path

        if temp_home:
            if original_home is None:
                os.environ.pop("HOME", None)
            else:
                os.environ["HOME"] = original_home
            temp_home.cleanup()


def build_text_analysis_prompt(data, selected_indicators):
    latest = data.iloc[-1]
    previous = data.iloc[-2] if len(data) > 1 else latest
    change_pct = ((latest["Close"] - previous["Close"]) / previous["Close"]) * 100

    lines = [
        "You are a Stock Trader specializing in Technical Analysis at a top financial institution.",
        "Analyze the following OHLCV and indicator summary and provide a buy/hold/sell recommendation.",
        "Base your recommendation only on the supplied market data and displayed technical indicators.",
        "First, provide the recommendation, then provide your detailed reasoning.",
        "",
        f"Date range: {data.index.min().date()} to {data.index.max().date()}",
        f"Latest open: {latest['Open']:.2f}",
        f"Latest high: {latest['High']:.2f}",
        f"Latest low: {latest['Low']:.2f}",
        f"Latest close: {latest['Close']:.2f}",
        f"Latest volume: {latest.get('Volume', 0):,.0f}",
        f"One-day close change: {change_pct:.2f}%",
    ]

    if "20-Day SMA" in selected_indicators:
        lines.append(f"20-day SMA: {data['Close'].rolling(window=20).mean().iloc[-1]:.2f}")
    if "20-Day EMA" in selected_indicators:
        lines.append(f"20-day EMA: {data['Close'].ewm(span=20).mean().iloc[-1]:.2f}")
    if "20-Day Bollinger Bands" in selected_indicators:
        sma = data["Close"].rolling(window=20).mean()
        std = data["Close"].rolling(window=20).std()
        lines.append(f"20-day Bollinger upper: {(sma + 2 * std).iloc[-1]:.2f}")
        lines.append(f"20-day Bollinger lower: {(sma - 2 * std).iloc[-1]:.2f}")
    if "VWAP" in selected_indicators and "Volume" in data:
        vwap = (data["Close"] * data["Volume"]).cumsum() / data["Volume"].cumsum()
        lines.append(f"VWAP: {vwap.iloc[-1]:.2f}")

    lines.append("")
    lines.append("Recent candles:")
    lines.append(data[["Open", "High", "Low", "Close", "Volume"]].tail(10).to_string())
    return "\n".join(lines)


# Set up Streamlit app
st.set_page_config(layout="wide")
st.title("AI-Powered Technical Stock Analysis Dashboard")
st.sidebar.header("Configuration")

# Input for stock ticker and date range
ticker = st.sidebar.text_input("Enter Stock Ticker (e.g., AAPL):", "AAPL")
start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2025-01-01"))
end_date = st.sidebar.date_input("End Date", value=pd.to_datetime("2026-05-03"))
st.session_state["stooq_api_key"] = st.sidebar.text_input(
    "Stooq API Key (optional):",
    type="password",
)

# Fetch stock data
if st.sidebar.button("Fetch Data"):
    try:
        stock_data = fetch_stock_data(ticker, start_date, end_date)
    except Exception as exc:
        st.session_state.pop("stock_data", None)
        st.error(f"Could not load stock data: {exc}")
    else:
        st.session_state["stock_data"] = stock_data
        st.success("Stock data loaded successfully!")

# Check if data is available
if "stock_data" in st.session_state:
    data = st.session_state["stock_data"]

    # Plot candlestick chart
    fig = go.Figure(data=[
        go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name="Candlestick"  # Replace "trace 0" with "Candlestick"
        )
    ])

    # Sidebar: Select technical indicators
    st.sidebar.subheader("Technical Indicators")
    indicators = st.sidebar.multiselect(
        "Select Indicators:",
        ["20-Day SMA", "20-Day EMA", "20-Day Bollinger Bands", "VWAP"],
        default=["20-Day SMA"]
    )

    # Helper function to add indicators to the chart
    def add_indicator(indicator):
        if indicator == "20-Day SMA":
            sma = data['Close'].rolling(window=20).mean()
            fig.add_trace(go.Scatter(x=data.index, y=sma, mode='lines', name='SMA (20)'))
        elif indicator == "20-Day EMA":
            ema = data['Close'].ewm(span=20).mean()
            fig.add_trace(go.Scatter(x=data.index, y=ema, mode='lines', name='EMA (20)'))
        elif indicator == "20-Day Bollinger Bands":
            sma = data['Close'].rolling(window=20).mean()
            std = data['Close'].rolling(window=20).std()
            bb_upper = sma + 2 * std
            bb_lower = sma - 2 * std
            fig.add_trace(go.Scatter(x=data.index, y=bb_upper, mode='lines', name='BB Upper'))
            fig.add_trace(go.Scatter(x=data.index, y=bb_lower, mode='lines', name='BB Lower'))
        elif indicator == "VWAP":
            data['VWAP'] = (data['Close'] * data['Volume']).cumsum() / data['Volume'].cumsum()
            fig.add_trace(go.Scatter(x=data.index, y=data['VWAP'], mode='lines', name='VWAP'))

    # Add selected indicators to the chart
    for indicator in indicators:
        add_indicator(indicator)

    fig.update_layout(xaxis_rangeslider_visible=False)
    st.plotly_chart(fig)

    # Analyze chart with LLaMA 3.2 Vision
    st.subheader("AI-Powered Analysis")
    if st.button("Run AI Analysis"):
        with st.spinner("Analyzing the chart, please wait..."):
            try:
                image_data = export_chart_image(fig)
            except RuntimeError as exc:
                st.warning(f"{exc} Running text-based analysis instead.")
                messages = [{
                    'role': 'user',
                    'content': build_text_analysis_prompt(data, indicators)
                }]
            else:
                # Prepare AI analysis request
                messages = [{
                    'role': 'user',
                    'content': """You are a Stock Trader specializing in Technical Analysis at a top financial institution.
                                Analyze the stock chart's technical indicators and provide a buy/hold/sell recommendation.
                                Base your recommendation only on the candlestick chart and the displayed technical indicators.
                                First, provide the recommendation, then, provide your detailed reasoning.
                    """,
                    'images': [image_data]
                }]

            try:
                response = ollama.chat(model='llama3.2-vision', messages=messages)
            except Exception as exc:
                st.error(f"Could not run AI analysis: {exc}")
                st.stop()

            # Display AI analysis result
            st.write("**AI Analysis Results:**")
            st.write(response["message"]["content"])
