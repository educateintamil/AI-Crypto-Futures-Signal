import json
import time
from datetime import datetime, timezone
import streamlit as st
import websocket

st.set_page_config(page_title="Binance Futures WebSocket Test", page_icon="🔌", layout="wide")
st.title("🔌 Binance USDⓈ-M Futures WebSocket Test")
st.caption("Diagnostic only · Public market data · No API key · No trading")
st.info("This temporary page tests whether the Render server can receive Binance Futures market streams. A successful connection does not by itself authorize AI signals; candle freshness and completeness must be validated separately.")

symbols = ["btcusdt", "ethusdt", "solusdt"]
intervals = ["15m", "1h", "4h"]
streams = []
for symbol in symbols:
    streams.append(f"{symbol}@ticker")
    for interval in intervals:
        streams.append(f"{symbol}@kline_{interval}")
url = "wss://fstream.binance.com/market/stream?streams=" + "/".join(streams)

if st.button("Test Binance WebSocket now", type="primary"):
    received_tickers = {}
    received_klines = {}
    errors = []
    started = time.time()
    ws = None
    try:
        ws = websocket.create_connection(url, timeout=3, enable_multithread=True)
        st.success("WebSocket handshake connected. Waiting for market events...")
        deadline = time.time() + 12
        while time.time() < deadline:
            try:
                raw = ws.recv()
                if not raw:
                    continue
                message = json.loads(raw)
                data = message.get("data", message)
                stream = message.get("stream", "")
                event = data.get("e")
                if event == "24hrTicker":
                    sym = data.get("s", "").upper()
                    if sym in {"BTCUSDT", "ETHUSDT", "SOLUSDT"}:
                        received_tickers[sym] = {
                            "price": data.get("c"),
                            "event_time": data.get("E"),
                            "received_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")
                        }
                elif event == "kline":
                    k = data.get("k", {})
                    key = (data.get("s", "").upper(), k.get("i"))
                    received_klines[key] = {
                        "close": k.get("c"),
                        "closed": bool(k.get("x")),
                        "close_time": k.get("T"),
                        "event_time": data.get("E")
                    }
            except websocket.WebSocketTimeoutException:
                continue
        elapsed = round(time.time() - started, 1)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")
        elapsed = round(time.time() - started, 1)
    finally:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    st.subheader("Live ticker results")
    cols = st.columns(3)
    for col, sym in zip(cols, ["BTCUSDT", "ETHUSDT", "SOLUSDT"]):
        item = received_tickers.get(sym)
        if item:
            try:
                price = float(item["price"])
                col.metric(sym, f"{price:,.6f}")
                col.caption(f"Event time: {datetime.fromtimestamp(item['event_time']/1000, timezone.utc).strftime('%H:%M:%S UTC')}")
            except Exception:
                col.metric(sym, "Received; parse issue")
        else:
            col.metric(sym, "Not received")

    st.subheader("Candlestick stream results")
    rows = []
    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        for interval in intervals:
            item = received_klines.get((sym, interval))
            rows.append({
                "Symbol": sym,
                "Timeframe": interval,
                "Event received": "YES" if item else "NO",
                "Latest streamed close": item.get("close") if item else "—",
                "Current candle closed": ("YES" if item["closed"] else "NO (forming candle)") if item else "—",
                "Event time UTC": datetime.fromtimestamp(item["event_time"]/1000, timezone.utc).strftime("%H:%M:%S") if item else "—"
            })
    st.dataframe(rows, use_container_width=True, hide_index=True)
    ticker_count = len(received_tickers)
    kline_count = len(received_klines)
    st.write(f"**Received:** {ticker_count}/3 ticker streams; {kline_count}/9 kline streams; test duration {elapsed}s.")
    if errors:
        st.error("WebSocket connection failed: " + "; ".join(errors))
    elif ticker_count == 3 and kline_count == 9:
        st.success("All requested streams produced events. This confirms WebSocket reachability from the Render server at test time.")
    else:
        st.warning("Partial WebSocket data received. Do not enable directional signals. Repeat later and inspect which streams are missing.")
    st.caption("This test only observes events during a short connection window. It does not download historical candle warm-up data and does not prove a full signal pipeline is ready.")
else:
    st.warning("Click the test button to make one short WebSocket connection (up to about 12 seconds).")

st.caption("Official endpoint: wss://fstream.binance.com/market · Streams: ticker + kline_15m/kline_1h/kline_4h")
