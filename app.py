import streamlit as st
import pandas as pd
import numpy as np
import requests
import io
import zipfile
import calendar
import plotly.graph_objects as go
import threading
import time
import json
import websocket
from collections import deque
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from datetime import datetime, timezone

st.set_page_config(page_title="Hybrid AI Crypto Futures Signals", page_icon="📊", layout="wide")
BASE_URL = "https://fapi.binance.com"
WS_URL = "wss://fstream.binance.com/market/stream?streams="
SYMBOLS = {"Bitcoin": "BTCUSDT", "Ethereum": "ETHUSDT", "Solana": "SOLUSDT"}
TIMEFRAMES = ["15m", "1h", "4h"]
FEATURES = [
    "ret1", "ret4", "rsi", "macd_hist", "ema_gap", "ema_slope",
    "atr_pct", "vwap_gap", "volume_ratio", "range_pct",
    "rsi_1h", "ema_gap_1h", "macd_hist_1h",
    "rsi_4h", "ema_gap_4h", "macd_hist_4h"
]
CLASS_NAMES = {0: "SHORT", 1: "WAIT", 2: "LONG"}
KLINE_COLUMNS = ["open_time","open","high","low","close","volume","close_time",
                 "quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]

st.markdown("""
<style>
.block-container {padding-top:1.1rem;padding-bottom:2rem}
div[data-testid="stMetric"] {background:rgba(128,128,128,.07);padding:10px;border-radius:10px}
</style>
""", unsafe_allow_html=True)

st.info("Data source: Binance USD-M Futures. Historical REST/archive candles are used only for model training and indicator warm-up. Live signal authorization requires a completed candle received from Binance's official WebSocket for each of 15m, 1h and 4h. If a WebSocket close event has not yet been received or is stale, the app displays WAIT. Archive candles are never treated as live.")

class BinanceKlineStream:
    """Persistent in-process WebSocket collector; stores only exchange-confirmed closed kline events."""
    def __init__(self):
        self.lock = threading.Lock()
        self.latest = {}
        self.status = "Starting"
        self.last_message_utc = None
        self.last_error = None
        self.thread = None
        self.stop_event = threading.Event()

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.thread = threading.Thread(target=self._run, daemon=True, name="binance-kline-ws")
        self.thread.start()

    def _on_open(self, ws):
        with self.lock:
            self.status = "Connected"
            self.last_error = None

    def _on_message(self, ws, message):
        try:
            payload = json.loads(message)
            data = payload.get("data", payload)
            k = data.get("k")
            if not k:
                return
            with self.lock:
                self.last_message_utc = pd.Timestamp.now(tz="UTC")
                if bool(k.get("x")):
                    symbol = str(k["s"]).upper()
                    interval = str(k["i"])
                    if symbol in SYMBOLS.values() and interval in TIMEFRAMES:
                        row = {
                            "open_time": pd.to_datetime(int(k["t"]), unit="ms", utc=True),
                            "open": float(k["o"]), "high": float(k["h"]),
                            "low": float(k["l"]), "close": float(k["c"]),
                            "volume": float(k["v"]),
                            "close_time": pd.to_datetime(int(k["T"]), unit="ms", utc=True),
                            "quote_volume": float(k.get("q", 0)),
                            "trades": int(k.get("n", 0)),
                            "taker_buy_base": float(k.get("V", 0)),
                            "taker_buy_quote": float(k.get("Q", 0)),
                            "ignore": 0,
                            "data_source": "Binance USD-M Futures WebSocket (confirmed closed candle)"
                        }
                        self.latest[(symbol, interval)] = row
        except Exception as exc:
            with self.lock:
                self.last_error = f"Message parse: {type(exc).__name__}: {str(exc)[:120]}"

    def _on_error(self, ws, error):
        with self.lock:
            self.status = "Connection error"
            self.last_error = str(error)[:200]

    def _on_close(self, ws, code, message):
        with self.lock:
            self.status = "Disconnected; reconnecting"

    def _run(self):
        streams = [f"{sym.lower()}@kline_{tf}" for sym in SYMBOLS.values() for tf in TIMEFRAMES]
        url = WS_URL + "/".join(streams)
        while not self.stop_event.is_set():
            try:
                app = websocket.WebSocketApp(url, on_open=self._on_open,
                    on_message=self._on_message, on_error=self._on_error, on_close=self._on_close)
                app.run_forever(ping_interval=150, ping_timeout=20, reconnect=0)
            except Exception as exc:
                with self.lock:
                    self.status = "Connection error"
                    self.last_error = f"{type(exc).__name__}: {str(exc)[:180]}"
            self.stop_event.wait(5)

    def snapshot(self, symbol, interval):
        with self.lock:
            return self.latest.get((symbol, interval)), self.status, self.last_message_utc, self.last_error

@st.cache_resource(show_spinner=False)
def get_ws_manager():
    manager = BinanceKlineStream()
    manager.start()
    return manager

ws_manager = get_ws_manager()

@st.cache_data(ttl=6*60*60, show_spinner=False)
def _download_archive_file(url):
    response = requests.get(url, timeout=30)
    if response.status_code == 404:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith('.csv')]
        if not csv_names:
            return pd.DataFrame(columns=KLINE_COLUMNS)
        with archive.open(csv_names[0]) as csv_file:
            frame = pd.read_csv(csv_file, header=None)
    if frame.empty:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    frame = frame.iloc[:, :len(KLINE_COLUMNS)]
    frame.columns = KLINE_COLUMNS[:len(frame.columns)]
    return frame

def _previous_months(count):
    now = datetime.now(timezone.utc)
    year, month = now.year, now.month
    result = []
    for _ in range(count):
        month -= 1
        if month == 0:
            month, year = 12, year - 1
        result.append((year, month))
    return result

@st.cache_data(ttl=60*60, show_spinner=False)
def _fetch_archive_klines(symbol, interval, limit=1500):
    months_back = {"15m": 1, "1h": 2, "4h": 6}.get(interval, 2)
    frames = []
    for year, month in _previous_months(months_back):
        ym = f"{year}-{month:02d}"
        url = (f"https://data.binance.vision/data/futures/um/monthly/klines/"
               f"{symbol}/{interval}/{symbol}-{interval}-{ym}.zip")
        try:
            part = _download_archive_file(url)
            if not part.empty: frames.append(part)
        except requests.RequestException: continue
        except (zipfile.BadZipFile, pd.errors.ParserError, ValueError): continue
    today = datetime.now(timezone.utc).date()
    for days_ago in (1, 2):
        day = today - pd.Timedelta(days=int(days_ago), unit="D")
        day_text = day.strftime("%Y-%m-%d")
        url = (f"https://data.binance.vision/data/futures/um/daily/klines/"
               f"{symbol}/{interval}/{symbol}-{interval}-{day_text}.zip")
        try:
            part = _download_archive_file(url)
            if not part.empty: frames.append(part)
        except requests.RequestException: continue
        except (zipfile.BadZipFile, pd.errors.ParserError, ValueError): continue
    if not frames:
        raise RuntimeError("Binance REST is unavailable and Binance Public Data Archive could not be reached.")
    d = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["open_time"]).sort_values("open_time")
    for c in ["open_time", "close_time"]: d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ["open","high","low","close","volume","quote_volume","taker_buy_base","taker_buy_quote"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["open_time"] = pd.to_datetime(d["open_time"], unit="ms", utc=True)
    d["close_time"] = pd.to_datetime(d["close_time"], unit="ms", utc=True)
    d = d[d.close_time < pd.Timestamp.now(tz="UTC")].copy()
    if d.empty: raise RuntimeError("Binance archive returned no completed candles.")
    d["data_source"] = "Binance Public Data Archive (historical; not live)"
    return d.tail(limit).reset_index(drop=True)

@st.cache_data(ttl=60, show_spinner=False)
def fetch_klines(symbol, interval, limit=1500):
    url = f"{BASE_URL}/fapi/v1/klines"
    try:
        r = requests.get(url, params={"symbol":symbol,"interval":interval,"limit":limit}, timeout=20)
        r.raise_for_status()
        raw = r.json()
        if not isinstance(raw, list) or not raw: raise ValueError("Binance returned no candle data.")
        d = pd.DataFrame(raw, columns=KLINE_COLUMNS)
        d["data_source"] = "Binance USD-M Futures REST API (historical/warm-up)"
    except requests.RequestException:
        d = _fetch_archive_klines(symbol, interval, limit)
    for c in ["open","high","low","close","volume","quote_volume","taker_buy_base","taker_buy_quote"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if not pd.api.types.is_datetime64_any_dtype(d["open_time"]):
        d["open_time"] = pd.to_datetime(d["open_time"], unit="ms", utc=True)
        d["close_time"] = pd.to_datetime(d["close_time"], unit="ms", utc=True)
    d = d[d.close_time < pd.Timestamp.now(tz="UTC")].copy()
    return d.reset_index(drop=True)

def fetch_analysis_klines(symbol, interval, limit=1500):
    """Historical candles warm up indicators; newest row is replaced only by a WS-confirmed close."""
    history = fetch_klines(symbol, interval, limit)
    ws_row, status, last_message, error = ws_manager.snapshot(symbol, interval)
    if ws_row is not None:
        new = pd.DataFrame([ws_row])
        history = pd.concat([history, new], ignore_index=True)
        history = history.drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time")
        history = history.tail(limit).reset_index(drop=True)
    return history, ws_row, status, last_message, error

def indicators(d):
    x = d.copy()
    c,h,l,v = x.close,x.high,x.low,x.volume
    x["ema20"] = c.ewm(span=20, adjust=False).mean()
    x["ema50"] = c.ewm(span=50, adjust=False).mean()
    x["ema200"] = c.ewm(span=200, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    x["rsi"] = (100 - 100/(1 + gain/loss.replace(0,np.nan))).fillna(50)
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    x["macd"] = e12-e26
    x["macd_signal"] = x.macd.ewm(span=9, adjust=False).mean()
    x["macd_hist"] = x.macd-x.macd_signal
    prev = c.shift(1)
    tr = pd.concat([(h-l),(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    typical=(h+l+c)/3
    x["vwap48"]=(typical*v).rolling(48).sum()/v.rolling(48).sum()
    x["vol_avg"] = v.rolling(20).mean()
    x["ret1"] = c.pct_change()
    x["ret4"] = c.pct_change(4)
    x["ema_gap"] = (x.ema20-x.ema50)/c
    x["ema_slope"] = x.ema20.pct_change(4)
    x["atr_pct"] = x.atr/c
    x["vwap_gap"] = (c-x.vwap48)/c
    x["volume_ratio"] = v/x.vol_avg
    x["range_pct"] = (h-l)/c
    return x

def add_htf_features(base15, htf, suffix):
    h = indicators(htf)[["close_time","rsi","ema_gap","macd_hist"]].copy()
    h = h.rename(columns={"rsi":f"rsi_{suffix}","ema_gap":f"ema_gap_{suffix}","macd_hist":f"macd_hist_{suffix}"})
    left = base15.sort_values("close_time")
    right = h.sort_values("close_time")
    return pd.merge_asof(left, right, on="close_time", direction="backward")

def build_features(symbol, training=False):
    if training:
        d15 = indicators(fetch_klines(symbol,"15m"))
        d1 = fetch_klines(symbol,"1h")
        d4 = fetch_klines(symbol,"4h")
    else:
        h15,_,_,_,_ = fetch_analysis_klines(symbol,"15m")
        h1,_,_,_,_ = fetch_analysis_klines(symbol,"1h")
        h4,_,_,_,_ = fetch_analysis_klines(symbol,"4h")
        d15 = indicators(h15); d1 = h1; d4 = h4
    x = add_htf_features(d15,d1,"1h")
    x = add_htf_features(x,d4,"4h")
    x["symbol_code"] = {"BTCUSDT":0,"ETHUSDT":1,"SOLUSDT":2}[symbol]
    return x, {"15m":d15,"1h":indicators(d1),"4h":indicators(d4)}

def make_barrier_labels(d, horizon=16, stop_atr=1.0, target_atr=1.5):
    close=d.close.to_numpy(); high=d.high.to_numpy(); low=d.low.to_numpy(); atr=d.atr.to_numpy()
    y=np.full(len(d),np.nan)
    for i in range(len(d)-horizon-1):
        if not np.isfinite(atr[i]) or atr[i] <= 0: continue
        entry=close[i]; long_tp=entry+target_atr*atr[i]; long_sl=entry-stop_atr*atr[i]
        short_tp=entry-target_atr*atr[i]; short_sl=entry+stop_atr*atr[i]; outcome=1
        for j in range(i+1,min(i+horizon+1,len(d))):
            long_stop_hit=low[j] <= long_sl; long_target_hit=high[j] >= long_tp
            short_stop_hit=high[j] >= short_sl; short_target_hit=low[j] <= short_tp
            if (long_stop_hit and long_target_hit) or (short_stop_hit and short_target_hit): outcome=1; break
            if long_target_hit: outcome=2; break
            if long_stop_hit: outcome=0; break
            if short_target_hit: outcome=0; break
            if short_stop_hit: outcome=2; break
        y[i]=outcome
    return y

@st.cache_resource(show_spinner=False)
def train_models():
    datasets=[]
    for symbol in SYMBOLS.values():
        x,_=build_features(symbol,training=True)
        x["target"]=make_barrier_labels(x)
        x=x.dropna(subset=FEATURES+["target"]).copy(); datasets.append(x)
    all_data=pd.concat(datasets,ignore_index=True).sort_values("close_time")
    cut=int(len(all_data)*0.80); train=all_data.iloc[:cut]; test=all_data.iloc[cut:]
    if len(train)<250 or len(test)<50 or train.target.nunique()<2:
        raise ValueError("Not enough diverse labelled history to train. Try again later.")
    X_train=train[FEATURES+["symbol_code"]]; y_train=train.target.astype(int)
    X_test=test[FEATURES+["symbol_code"]]; y_test=test.target.astype(int)
    rf=Pipeline([("imputer",SimpleImputer(strategy="median")),("model",RandomForestClassifier(n_estimators=250,max_depth=7,min_samples_leaf=12,class_weight="balanced_subsample",random_state=42,n_jobs=-1))])
    try:
        from xgboost import XGBClassifier
        boost=Pipeline([("imputer",SimpleImputer(strategy="median")),("model",XGBClassifier(n_estimators=180,max_depth=3,learning_rate=0.04,subsample=0.85,colsample_bytree=0.85,objective="multi:softprob",num_class=3,eval_metric="mlogloss",random_state=42,n_jobs=2))])
        boost_name="XGBoost"
    except Exception:
        boost=Pipeline([("imputer",SimpleImputer(strategy="median")),("model",HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,learning_rate=0.05,l2_regularization=2.0,random_state=42))])
        boost_name="Histogram Gradient Boosting (XGBoost fallback)"
    rf.fit(X_train,y_train); boost.fit(X_train,y_train)
    p=(rf.predict_proba(X_test)+boost.predict_proba(X_test))/2; pred=np.argmax(p,axis=1)
    metrics={"samples":len(all_data),"train":len(train),"test":len(test),"accuracy":accuracy_score(y_test,pred),"balanced_accuracy":balanced_accuracy_score(y_test,pred),"report":classification_report(y_test,pred,labels=[0,1,2],target_names=["SHORT","WAIT","LONG"],zero_division=0)}
    return rf,boost,boost_name,metrics

def trend_score(row):
    score=0; reasons=[]
    if row.close>row.ema20>row.ema50: score+=2; reasons.append("Price above EMA20 and EMA50")
    elif row.close<row.ema20<row.ema50: score-=2; reasons.append("Price below EMA20 and EMA50")
    if row.macd_hist>0: score+=1; reasons.append("MACD histogram positive")
    elif row.macd_hist<0: score-=1; reasons.append("MACD histogram negative")
    if row.rsi>=55: score+=1; reasons.append("RSI bullish")
    elif row.rsi<=45: score-=1; reasons.append("RSI bearish")
    if pd.notna(row.vwap48):
        if row.close>row.vwap48: score+=1; reasons.append("Above rolling VWAP")
        else: score-=1; reasons.append("Below rolling VWAP")
    if pd.notna(row.vol_avg) and row.volume>1.2*row.vol_avg:
        reasons.append("Volume expansion"); score += 1 if row.close>row.open else -1
    return score,reasons

def fmt(v):
    if v is None or not np.isfinite(v): return "—"
    return f"${v:,.2f}" if abs(v)>=1 else f"${v:.6f}"

def make_chart(df,title):
    d=df.tail(100)
    fig=go.Figure([go.Candlestick(x=d.open_time,open=d.open,high=d.high,low=d.low,close=d.close,name="Price")])
    fig.add_trace(go.Scatter(x=d.open_time,y=d.ema20,name="EMA20",line=dict(width=1)))
    fig.add_trace(go.Scatter(x=d.open_time,y=d.ema50,name="EMA50",line=dict(width=1)))
    fig.update_layout(title=title,height=340,xaxis_rangeslider_visible=False,margin=dict(l=5,r=5,t=40,b=5))
    return fig

st.title("📊 Hybrid AI Crypto Futures Signals")
st.caption("Binance USDⓈ-M · BTC / ETH / SOL · 15m / 1h / 4h · Signal-only research dashboard")

@st.cache_data(ttl=300, show_spinner=False)
def fetch_live_tickers():
    checked_at = pd.Timestamp.now(tz="UTC")
    try:
        response = requests.get(f"{BASE_URL}/fapi/v1/ticker/price", timeout=10)
        response.raise_for_status(); payload = response.json()
        if not isinstance(payload, list): raise ValueError("Unexpected Binance all-symbol ticker response")
        wanted = set(SYMBOLS.values())
        prices = {item.get("symbol"): float(item["price"]) for item in payload if isinstance(item, dict) and item.get("symbol") in wanted and "price" in item}
        return {"prices": prices, "checked_at": checked_at, "error": None}
    except Exception as exc:
        return {"prices": {}, "checked_at": checked_at, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}

st.subheader("🔴 Binance Live Price Connection Test")
ticker_result = fetch_live_tickers(); live_cols = st.columns(3); live_ok = 0
for col, (coin_name, coin_symbol) in zip(live_cols, SYMBOLS.items()):
    live_price = ticker_result["prices"].get(coin_symbol)
    if live_price is not None:
        live_ok += 1; col.metric(coin_symbol, f"${live_price:,.4f}", help="Live ticker response received by the Render server.")
        col.caption(f"LIVE API · checked {ticker_result['checked_at'].strftime('%H:%M:%S UTC')}")
    else:
        col.metric(coin_symbol, "Unavailable"); detail=ticker_result["error"] or "Symbol was not present in Binance response."; col.caption(f"Live API unavailable: {detail[:120]}")
if live_ok == len(SYMBOLS): st.success("All three live tickers were received. Closed-candle signal data is independently validated through WebSocket.")
elif live_ok: st.warning(f"Live ticker reachable for {live_ok}/{len(SYMBOLS)} markets.")
else: st.error("No live ticker prices were received. Archive candles cannot authorize fresh signals.")

with st.expander("WebSocket candle connection status", expanded=True):
    with ws_manager.lock:
        ws_status = ws_manager.status; ws_error = ws_manager.last_error; ws_last = ws_manager.last_message_utc
    st.write(f"Connection: **{ws_status}**")
    st.write(f"Last WebSocket message: **{ws_last.strftime('%Y-%m-%d %H:%M:%S UTC') if ws_last is not None else 'No message received yet'}**")
    if ws_error: st.caption(f"Latest connection detail: {ws_error}")
    st.caption("The app listens to 9 official kline streams. Only exchange events marked as a fully closed candle are saved for signal validation. After deployment, allow the relevant 15m/1h/4h candles to close before expecting a signal.")

with st.sidebar:
    st.header("Markets"); chosen=st.multiselect("Select coins",list(SYMBOLS.keys()),default=list(SYMBOLS.keys()))
    if st.button("Refresh market data",use_container_width=True): st.cache_data.clear()
    st.divider(); st.markdown("**Conservative filters**")
    st.write("• All 3 timeframes must agree"); st.write("• ML must agree with technical direction"); st.write("• Minimum model probability: 65%"); st.write("• Otherwise: WAIT")
    st.caption("No exchange API key or trading permission is used.")
if not chosen: st.info("Choose at least one market."); st.stop()

with st.spinner("Training models from historical candles and checking WebSocket-closed candles..."):
    try: rf,boost,boost_name,metrics=train_models()
    except Exception as e:
        st.error(f"Model training could not complete: {e}"); st.info("Historical data is required for model training. Check cloud access and retry."); st.stop()

with st.expander("Model validation report",expanded=False):
    m1,m2,m3=st.columns(3); m1.metric("Historical labelled samples",f'{metrics["samples"]:,}'); m2.metric("Chronological holdout accuracy",f'{metrics["accuracy"]:.1%}'); m3.metric("Holdout balanced accuracy",f'{metrics["balanced_accuracy"]:.1%}')
    st.caption(f"Models: Random Forest + {boost_name}. Holdout metrics are not a live win rate or a guarantee of future results."); st.code(metrics["report"])

for name in chosen:
    symbol=SYMBOLS[name]; st.header(f"{name} · {symbol}")
    try:
        x,raw=build_features(symbol); last=x.iloc[-1]
        model_input=pd.DataFrame([{f:last[f] for f in FEATURES+["symbol_code"]}])
        p=(rf.predict_proba(model_input)[0]+boost.predict_proba(model_input)[0])/2
        pred=int(np.argmax(p)); model_prob=float(p[pred])
        tf_rows={tf:raw[tf].iloc[-1] for tf in TIMEFRAMES}; tf_scores={tf:trend_score(tf_rows[tf]) for tf in TIMEFRAMES}
        signs=[np.sign(tf_scores[t][0]) for t in TIMEFRAMES]
        if all(s>0 for s in signs): tech="LONG"
        elif all(s<0 for s in signs): tech="SHORT"
        else: tech="WAIT"
        ml=CLASS_NAMES[pred]; quality_issues=[]
        max_age={"15m":pd.Timedelta(minutes=30),"1h":pd.Timedelta(hours=2),"4h":pd.Timedelta(hours=8)}
        now_utc=pd.Timestamp.now(tz="UTC")
        for check_tf in TIMEFRAMES:
            check_frame=raw[check_tf]; check_last=check_frame.iloc[-1]
            source_name=str(check_last.get("data_source","Unknown source")); candle_age=now_utc-check_last.close_time
            if "Binance USD-M Futures WebSocket (confirmed closed candle)" not in source_name:
                quality_issues.append(f"{check_tf}: no WebSocket-confirmed closed candle received yet")
            if candle_age < pd.Timedelta(seconds=0) or candle_age > max_age[check_tf]:
                quality_issues.append(f"{check_tf}: last WebSocket closed candle is stale ({candle_age})")
        if quality_issues: signal="WAIT – STALE DATA"
        elif ml==tech and ml in ("LONG","SHORT") and model_prob>=0.65: signal=ml
        else: signal="WAIT"
        entry=float(tf_rows["15m"].close); atr=float(tf_rows["15m"].atr)
        if signal=="LONG": stop=entry-1.5*atr; risk=entry-stop; targets=[entry+risk,entry+1.5*risk,entry+2.5*risk]
        elif signal=="SHORT": stop=entry+1.5*atr; risk=stop-entry; targets=[entry-risk,entry-1.5*risk,entry-2.5*risk]
        else: stop=None; targets=[]
        c1,c2,c3,c4=st.columns(4); c1.metric("Last closed 15m price",fmt(entry)); c2.metric("Final signal",signal); c3.metric("ML top-class probability",f"{model_prob:.1%}"); c4.metric("Technical direction",tech)
        st.caption(f"ML classification: {ml} · Model probability is not calibrated unless separately validated. 15m candle close: {tf_rows['15m'].close_time.strftime('%Y-%m-%d %H:%M UTC')}")
        if quality_issues:
            st.error("WAIT – STALE DATA. Directional signals require a fresh WebSocket-confirmed closed candle on all 15m/1h/4h timeframes.")
            for issue in quality_issues: st.write(f"• {issue}")
        elif signal=="WAIT": st.warning("WAIT — technical and machine-learning conditions do not both confirm the same direction with the required threshold.")
        else:
            a,b,c,d=st.columns(4); a.metric("Entry reference",fmt(entry)); b.metric("Stop reference",fmt(stop)); c.metric("Target 1 (1R)",fmt(targets[0])); d.metric("Target 2.5R",fmt(targets[2]))
            st.info(f"Intermediate target (1.5R): {fmt(targets[1])}. Levels are references, not orders or guaranteed fills.")
        tab=[]
        for tf in TIMEFRAMES:
            r=tf_rows[tf]; sc,why=tf_scores[tf]
            tab.append({"Timeframe":tf,"Trend score":sc,"Close":fmt(r.close),"RSI":round(float(r.rsi),1),"EMA20":fmt(r.ema20),"EMA50":fmt(r.ema50),"MACD histogram":"Positive" if r.macd_hist>0 else "Negative","Candle source":str(r.get("data_source","Unknown"))})
        st.dataframe(pd.DataFrame(tab),use_container_width=True,hide_index=True)
        with st.expander("Signal explanation"):
            st.write(f"Technical direction: **{tech}**. Machine-learning class: **{ml}**.")
            for tf in TIMEFRAMES:
                sc,why=tf_scores[tf]; st.markdown(f"**{tf} (score {sc})**"); st.write(", ".join(why) if why else "Mixed/neutral indicators.")
        tf=st.selectbox("Chart timeframe",TIMEFRAMES,key=f"tf_{symbol}"); st.plotly_chart(make_chart(raw[tf],f"{symbol} · {tf}"),use_container_width=True)
    except Exception as e: st.error(f"Unable to analyse {symbol}: {e}")

st.divider(); st.subheader("Important risk notice")
st.warning("""This is an experimental research tool, not financial advice and not a promise of profitable signals. Crypto futures can cause rapid losses and liquidation. Use paper trading first. Model probabilities may be poorly calibrated, historical samples may be regime-dependent, and holdout classification metrics are not equivalent to a tradable strategy's net return. Fees, funding, slippage, latency and stop execution can materially change outcomes. This app never places orders.""")
