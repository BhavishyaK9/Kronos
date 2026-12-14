"""
Kronos -> HeatCharting bridge.

Fetches recent OHLCV candles from Yahoo Finance, runs a Kronos forecast,
and writes a Pine Script v5 indicator that draws the forecast candles
(plus a likely range band) to the right of the last bar. Paste the
generated .pine file into HeatCharting's Pine Editor and click "Add to chart".

Example:
    python heatcharting_bridge/kronos_to_pine.py --symbol BTC-USD --interval 1h
    python heatcharting_bridge/kronos_to_pine.py --symbol GC=F --interval 15m --pred-len 32
    python heatcharting_bridge/kronos_to_pine.py --symbol ^NSEI --interval 5m

The forecast is a snapshot: re-run the script to refresh it.
"""
import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: E402

MODELS = {
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}

# Yahoo interval -> (pandas offset, max range Yahoo allows for that interval)
INTERVALS = {
    "1m": ("1min", "7d"),
    "5m": ("5min", "60d"),
    "15m": ("15min", "60d"),
    "30m": ("30min", "60d"),
    "1h": ("1h", "730d"),
    "1d": ("1D", "10y"),
}


def fetch_yahoo(symbol: str, interval: str) -> pd.DataFrame:
    rng = INTERVALS[interval][1]
    url = (f"https://query2.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
           f"?interval={interval}&range={rng}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    res = data["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "timestamps": pd.to_datetime(res["timestamp"], unit="s", utc=True),
        "open": q["open"], "high": q["high"], "low": q["low"],
        "close": q["close"], "volume": q["volume"],
    }).dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0).astype(float)
    step = pd.Timedelta(INTERVALS[interval][0])
    if interval != "1d" and len(df) > 2:
        # Yahoo appends a live tick stamped off the bar grid (e.g. 04:30:09); it is not a closed bar.
        # Use the series' own offset (NIFTY hourly bars sit at :15), not the clock's.
        offset = df["timestamps"] - df["timestamps"].dt.floor(step)
        df = df[offset == offset.mode().iloc[0]]
    df = df.drop_duplicates("timestamps").sort_values("timestamps").reset_index(drop=True)
    # Drop the still-forming last candle so the model only sees closed bars.
    if interval != "1d" and df["timestamps"].iloc[-1] + step > pd.Timestamp.now(tz="UTC"):
        df = df.iloc[:-1]
    return df


def trading_hours(symbol: str):
    """(weekday, hour) pairs the market traded in, from ~60 days of hourly bars, or None for 24/7."""
    url = (f"https://query2.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
           f"?interval=1h&range=60d")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        ts = pd.to_datetime(json.load(r)["chart"]["result"][0]["timestamp"], unit="s", utc=True)
    pairs = set(zip(ts.weekday, ts.hour))
    return None if len(pairs) >= 7 * 24 - 2 else pairs  # crypto: every hour of every day


def future_timestamps(hist: pd.Series, interval: str, n: int, start=None, hours=None) -> pd.DatetimeIndex:
    """Future bar times that follow the market's trading calendar.

    `hours`: (weekday, hour) pairs the market trades in, from trading_hours(); None means 24/7.
    Minutes-of-hour come from `hist` (the fetched intraday bars), so a market whose bars sit
    at :15 keeps them there. `start` is the last input bar (defaults to the end of `hist`).
    """
    step = pd.Timedelta(INTERVALS[interval][0])
    t = hist.iloc[-1] if start is None else start
    if interval == "1d":
        weekdays = set(hist.dt.weekday)
        out = []
        while len(out) < n:
            t += step
            if t.weekday() in weekdays:
                out.append(t)
        return pd.DatetimeIndex(out)
    # Minutes traded within each clock hour (NIFTY's 03:xx hour only trades from :45).
    # An hour seen with nearly every slot is treated as fully open, so a minute Yahoo
    # happened to leave out does not shift the forecast by a bar.
    per_hour = {}
    for h, m in zip(hist.dt.hour, hist.dt.minute):
        per_hour.setdefault(h, set()).add(m)
    slots_per_hour = max(1, int(pd.Timedelta("1h") / step))
    grid = set(hist.dt.minute)
    def minute_ok(h, m):
        seen = per_hour.get(h)
        if seen is None:
            return hours is None
        return m in seen or (len(seen) >= 0.9 * slots_per_hour and m in grid | {m} and (m * 60) % step.seconds == 0)
    out, guard = [], 0
    while len(out) < n and guard < n * 20000:
        t += step
        guard += 1
        if (hours is None or (t.weekday(), t.hour) in hours) and minute_ok(t.hour, t.minute):
            out.append(t)
    return pd.DatetimeIndex(out)


def run_forecast(df, hours, interval, lookback, pred_len, samples, model_name, temperature, top_p):
    model_id, tok_id, max_ctx = MODELS[model_name]
    tokenizer = KronosTokenizer.from_pretrained(tok_id)
    model = Kronos.from_pretrained(model_id)
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=max_ctx)

    lookback = min(lookback, max_ctx, len(df))
    x = df.iloc[-lookback:].reset_index(drop=True)
    x_df = x[["open", "high", "low", "close", "volume"]]
    x_ts = x["timestamps"].dt.tz_localize(None)
    y_ts = future_timestamps(df["timestamps"], interval, pred_len, start=x["timestamps"].iloc[-1], hours=hours)
    y_ts_naive = pd.Series(y_ts.tz_localize(None))

    # Independent sample paths in one batch -> median path + percentile band.
    paths = predictor.predict_batch(
        df_list=[x_df] * samples, x_timestamp_list=[x_ts] * samples,
        y_timestamp_list=[y_ts_naive] * samples, pred_len=pred_len,
        T=temperature, top_p=top_p, sample_count=1, verbose=False,
    )
    stack = np.stack([p[["open", "high", "low", "close"]].values for p in paths])  # (S, L, 4)
    med = np.median(stack, axis=0)
    # Keep candles internally consistent: high >= max(open, close), low <= min(open, close).
    o, h, l, c = med[:, 0], med[:, 1], med[:, 2], med[:, 3]
    h = np.maximum(h, np.maximum(o, c))
    l = np.minimum(l, np.minimum(o, c))
    lo_band = np.percentile(stack[:, :, 3], 10, axis=0)
    hi_band = np.percentile(stack[:, :, 3], 90, axis=0)
    fc = pd.DataFrame({"time": y_ts, "open": o, "high": h, "low": l, "close": c,
                       "p10": lo_band, "p90": hi_band})
    return x, fc


def fmt(arr, nd):
    return ", ".join(f"{v:.{nd}f}" for v in arr)


def build_pine(symbol, interval, model_name, samples, anchor, fc) -> str:
    price = float(anchor["close"])
    nd = 2 if price >= 100 else 4 if price >= 1 else 6
    times = ", ".join(str(int(t.value // 1_000_000)) for t in fc["time"])
    step_sec = int(pd.Timedelta(INTERVALS[interval][0]).total_seconds())
    made = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    last_close = fc["close"].iloc[-1]
    chg = (last_close / price - 1) * 100
    title = f"Kronos forecast {symbol} {interval}"
    return f"""//@version=5
// {title}
// Generated {made} by heatcharting_bridge/kronos_to_pine.py (Kronos-{model_name}, {samples} sample paths).
// Data: Yahoo Finance "{symbol}". Last input bar: {anchor['timestamps'].strftime('%Y-%m-%d %H:%M UTC')}, close {price:.{nd}f}.
// Forecast: {len(fc)} bars, median close at end {last_close:.{nd}f} ({chg:+.2f}%).
// This is a static snapshot. Re-run the script to refresh it. Not financial advice.
indicator("{title}", overlay=true, max_lines_count=500, max_boxes_count=500, max_labels_count=10)

showCandles = input.bool(true, "Show forecast candles")
showBand    = input.bool(true, "Show 10-90% range band")
rescale     = input.bool(true, "Match chart price at forecast start", tooltip="Scales the forecast so its start matches this chart's close at the anchor bar. Use it when the chart's feed differs slightly from Yahoo (e.g. XAUUSD spot vs GC=F futures).")
upCol   = input.color(color.new(#26a69a, 35), "Up candle")
dnCol   = input.color(color.new(#ef5350, 35), "Down candle")
bandCol = input.color(color.new(#7e57c2, 20), "Band")

ANCHOR_T     = {int(anchor['timestamps'].value // 1_000_000)}
ANCHOR_CLOSE = {price:.{nd}f}
STEP_SEC     = {step_sec}

var fT  = array.from({times})
var fO  = array.from({fmt(fc['open'], nd)})
var fH  = array.from({fmt(fc['high'], nd)})
var fL  = array.from({fmt(fc['low'], nd)})
var fC  = array.from({fmt(fc['close'], nd)})
var fLo = array.from({fmt(fc['p10'], nd)})
var fHi = array.from({fmt(fc['p90'], nd)})

// This chart's close on the last bar at or before the forecast start (the last assignment wins).
var float chartAnchor = na
if time <= ANCHOR_T
    chartAnchor := close
// Bar spacing measured from the chart itself (Resin's timeframe.in_seconds() defaults to 1 day).
barSec = math.min(time - time[1], time[1] - time[2], time[2] - time[3]) / 1000

if barstate.islast
    k = rescale and not na(chartAnchor) ? chartAnchor / ANCHOR_CLOSE : 1.0
    halfW = int(STEP_SEC * 1000 * 0.35)
    n = array.size(fT)
    for i = 0 to n - 1
        t  = array.get(fT, i)
        o  = array.get(fO, i) * k
        h  = array.get(fH, i) * k
        l  = array.get(fL, i) * k
        c  = array.get(fC, i) * k
        if showCandles
            col = c >= o ? upCol : dnCol
            line.new(t, h, t, l, xloc=xloc.bar_time, color=col, width=1)
            box.new(t - halfW, math.max(o, c), t + halfW, math.min(o, c), xloc=xloc.bar_time, border_color=col, bgcolor=col)
        if showBand and i > 0
            tp = array.get(fT, i - 1)
            line.new(tp, array.get(fHi, i - 1) * k, t, array.get(fHi, i) * k, xloc=xloc.bar_time, color=bandCol, style=line.style_dotted)
            line.new(tp, array.get(fLo, i - 1) * k, t, array.get(fLo, i) * k, xloc=xloc.bar_time, color=bandCol, style=line.style_dotted)
    tfNote = not na(barSec) and barSec != STEP_SEC ? "\\nSwitch chart to {interval} for alignment" : ""
    staleNote = time > array.get(fT, n - 1) ? "\\nForecast expired: re-run the script" : ""
    label.new(array.get(fT, 0), array.get(fH, 0) * k, "Kronos {interval} forecast\\nmade {made}" + tfNote + staleNote, xloc=xloc.bar_time, style=label.style_label_down, color=color.new(#7e57c2, 10), textcolor=color.white, size=size.small)
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="BTC-USD", help="Yahoo Finance ticker: BTC-USD, ETH-USD, GC=F (gold), ^NSEI (NIFTY 50), AAPL...")
    ap.add_argument("--interval", default="1h", choices=list(INTERVALS))
    ap.add_argument("--lookback", type=int, default=400, help="History bars fed to the model (capped at model context)")
    ap.add_argument("--pred-len", type=int, default=48, help="Bars to forecast (max 120 to stay within Pine drawing limits)")
    ap.add_argument("--samples", type=int, default=8, help="Independent sample paths for the median and range band")
    ap.add_argument("--model", default="small", choices=list(MODELS))
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--out", default=None, help="Output .pine path (default: heatcharting_bridge/out/<symbol>_<interval>.pine)")
    args = ap.parse_args()
    args.pred_len = min(args.pred_len, 120)

    df = fetch_yahoo(args.symbol, args.interval)
    if len(df) < 64:
        sys.exit(f"Only {len(df)} bars returned for {args.symbol} {args.interval}; need at least 64.")
    print(f"Fetched {len(df)} bars of {args.symbol} {args.interval}; last closed bar {df['timestamps'].iloc[-1]}")

    x, fc = run_forecast(df, trading_hours(args.symbol), args.interval, args.lookback, args.pred_len, args.samples,
                         args.model, args.temperature, args.top_p)
    anchor = x.iloc[-1]
    pine = build_pine(args.symbol, args.interval, args.model, args.samples, anchor, fc)

    safe = "".join(ch if ch.isalnum() else "_" for ch in args.symbol).strip("_")
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"{safe}_{args.interval}.pine")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(pine)
    fc.to_csv(out.replace(".pine", ".csv"), index=False)
    print(f"Last close {anchor['close']:.4f} -> forecast end {fc['close'].iloc[-1]:.4f} "
          f"(10-90% {fc['p10'].iloc[-1]:.4f} .. {fc['p90'].iloc[-1]:.4f})")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
