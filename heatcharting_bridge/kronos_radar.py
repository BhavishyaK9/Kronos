"""
Kronos Radar: a watchlist companion to HeatCharting's Flow Radar.

Flow Radar places each market by its distance to the nearest unmitigated
order block (OB) or fair-value gap (FVG). This script adds a forecast on top:
for each market in the watchlist it runs Kronos with many sample paths and
reports
  * bias and expected move over the horizon (median path),
  * P(up): share of paths that finish above the current close,
  * the nearest unmitigated OB/FVG above and below price, and
  * P(touch): share of paths that reach that zone within the horizon.

It writes one Pine v5 indicator. On HeatCharting it shows the watchlist as a
table, and on whichever watchlist market the chart is showing it draws the
forecast candles, the range band and the two zones.

Zones here are found with simple textbook rules on the candles Kronos sees;
they will not match Flow Radar's own zones exactly.

Example:
    python heatcharting_bridge/kronos_radar.py --interval 15m
    python heatcharting_bridge/kronos_radar.py --interval 1h --markets "BTCUSDT=BTC-USD,XAUUSD=GC=F"
"""
import argparse
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kronos_to_pine import INTERVALS, MODELS, fetch_yahoo, future_timestamps, trading_hours  # noqa: E402
from kronos_to_pine import Kronos, KronosTokenizer, KronosPredictor  # noqa: E402

# HeatCharting symbol = Yahoo ticker. The HeatCharting name is matched against the chart's ticker.
DEFAULT_MARKETS = "BTCUSDT=BTC-USD,ETHUSDT=ETH-USD,SOLUSDT=SOL-USD,XAUUSD=GC=F,NIFTY=^NSEI"


# ---------------------------------------------------------------- zones
def find_zones(df: pd.DataFrame):
    """Unmitigated bullish/bearish FVGs and order blocks in df (oldest first).

    Bullish FVG at bar i: low[i] > high[i-2]; zone [high[i-2], low[i]].
    Bullish OB: the last down candle in the 4 bars before that displacement; zone [low, high].
    A bullish zone is mitigated once a later bar trades down to its bottom
    (bearish zones mirror this). Returns a list of dicts.
    """
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(df)
    zones = []
    for i in range(2, n):
        if l[i] > h[i - 2]:
            zones.append(dict(kind="FVG", side="bull", bot=h[i - 2], top=l[i], i=i))
            for j in range(i - 1, max(i - 5, -1), -1):
                if c[j] < o[j]:
                    zones.append(dict(kind="OB", side="bull", bot=l[j], top=h[j], i=i))
                    break
        if h[i] < l[i - 2]:
            zones.append(dict(kind="FVG", side="bear", bot=h[i], top=l[i - 2], i=i))
            for j in range(i - 1, max(i - 5, -1), -1):
                if c[j] > o[j]:
                    zones.append(dict(kind="OB", side="bear", bot=l[j], top=h[j], i=i))
                    break
    live = []
    for z in zones:
        after = slice(z["i"] + 1, n)
        if z["side"] == "bull" and (l[after] <= z["bot"]).any():
            continue
        if z["side"] == "bear" and (h[after] >= z["top"]).any():
            continue
        live.append(z)
    return live


def nearest_zones(zones, price):
    """Nearest live zone fully above price and fully below price (None if none)."""
    above = [z for z in zones if z["bot"] > price]
    below = [z for z in zones if z["top"] < price]
    za = min(above, key=lambda z: z["bot"] - price, default=None)
    zb = min(below, key=lambda z: price - z["top"], default=None)
    return za, zb


# ---------------------------------------------------------------- forecast
def run_radar(markets, interval, lookback, pred_len, samples, model_name, temperature, top_p):
    model_id, tok_id, max_ctx = MODELS[model_name]
    predictor = KronosPredictor(Kronos.from_pretrained(model_id), KronosTokenizer.from_pretrained(tok_id),
                                device="cpu", max_context=max_ctx)
    lookback = min(lookback, max_ctx)

    inputs = []
    for hc_name, yahoo in markets:
        try:
            df = fetch_yahoo(yahoo, interval)
        except Exception as e:  # one bad ticker should not stop the radar
            print(f"  skip {hc_name} ({yahoo}): {e}")
            continue
        if len(df) < lookback:
            print(f"  skip {hc_name} ({yahoo}): only {len(df)} bars")
            continue
        x = df.iloc[-lookback:].reset_index(drop=True)
        y_ts = future_timestamps(df["timestamps"], interval, pred_len, start=x["timestamps"].iloc[-1], hours=trading_hours(yahoo))
        inputs.append((hc_name, yahoo, x, y_ts))
        print(f"  {hc_name:<8} {yahoo:<8} {len(df)} bars, last {x['timestamps'].iloc[-1]}")
    if not inputs:
        sys.exit("No market had enough data.")

    # One batch: every market x every sample path.
    df_list, xts_list, yts_list = [], [], []
    for _, _, x, y_ts in inputs:
        for _ in range(samples):
            df_list.append(x[["open", "high", "low", "close", "volume"]])
            xts_list.append(x["timestamps"].dt.tz_localize(None))
            yts_list.append(pd.Series(y_ts.tz_localize(None)))
    paths = predictor.predict_batch(df_list, xts_list, yts_list, pred_len=pred_len,
                                    T=temperature, top_p=top_p, sample_count=1, verbose=False)

    rows = []
    for m, (hc_name, yahoo, x, y_ts) in enumerate(inputs):
        p = np.stack([d[["open", "high", "low", "close"]].values for d in paths[m * samples:(m + 1) * samples]])
        price = float(x["close"].iloc[-1])
        med = np.median(p, axis=0)
        o, h, l, c = med.T
        h, l = np.maximum(h, np.maximum(o, c)), np.minimum(l, np.minimum(o, c))
        path_hi = np.maximum(p[:, :, 1], p[:, :, [0, 3]].max(axis=2)).max(axis=1)  # per-path highest high
        path_lo = np.minimum(p[:, :, 2], p[:, :, [0, 3]].min(axis=2)).min(axis=1)  # per-path lowest low
        za, zb = nearest_zones(find_zones(x), price)
        rows.append(dict(
            name=hc_name, yahoo=yahoo, anchor_t=x["timestamps"].iloc[-1], price=price,
            fc=pd.DataFrame({"time": y_ts, "open": o, "high": h, "low": l, "close": c,
                             "p10": np.percentile(p[:, :, 3], 10, axis=0),
                             "p90": np.percentile(p[:, :, 3], 90, axis=0)}),
            move=float(c[-1] / price - 1),
            p_up=float((p[:, -1, 3] > price).mean()),
            za=za, zb=zb,
            p_za=float((path_hi >= za["bot"]).mean()) if za else float("nan"),
            p_zb=float((path_lo <= zb["top"]).mean()) if zb else float("nan"),
        ))
    return rows


# ---------------------------------------------------------------- pine
def _num(v, nd=6):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "na"
    return f"{v:.8f}" if abs(v) < 1 else f"{v:.{nd}f}"


def _arr(vals, kind="float"):
    if not vals:
        return f"array.new_{kind}()"
    if kind == "string":
        return "array.from(" + ", ".join(f'"{v}"' for v in vals) + ")"
    if kind == "int":
        return "array.from(" + ", ".join(str(int(v)) for v in vals) + ")"
    return "array.from(" + ", ".join(_num(v, 4) for v in vals) + ")"


def build_pine(rows, interval, model_name, samples) -> str:
    L = len(rows[0]["fc"])
    step_sec = int(pd.Timedelta(INTERVALS[interval][0]).total_seconds())
    made = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    flat = lambda col: [v for r in rows for v in r["fc"][col]]  # noqa: E731
    ms = lambda t: int(pd.Timestamp(t).value // 1_000_000)  # noqa: E731
    zone = lambda r, k, f: (r[k][f] if r[k] else float("nan"))  # noqa: E731
    zlabel = lambda r, k: (f'{r[k]["kind"]}' if r[k] else "")  # noqa: E731

    lines = [f"""//@version=5
// Kronos Radar ({interval}) - companion to HeatCharting Flow Radar.
// Generated {made} by heatcharting_bridge/kronos_radar.py (Kronos-{model_name}, {samples} paths per market, {L}-bar horizon).
// Data: Yahoo Finance. Zones are simple OB/FVG rules, not Flow Radar's own. Static snapshot, not financial advice.
indicator("Kronos Radar {interval}", overlay=true, max_lines_count=500, max_boxes_count=500, max_labels_count=20)

showTable  = input.bool(true, "Show radar table")
showRadarLabel = input.bool(false, "Also show radar as a label", tooltip="Fallback if the table does not appear on your chart.")
tablePos   = input.string("Top right", "Table position", options=["Top right", "Top left", "Bottom right", "Bottom left"])
showFc     = input.bool(true, "Draw forecast on this chart")
showBand   = input.bool(true, "Show 10-90% band")
showZones  = input.bool(true, "Show nearest zones")
forceMkt   = input.string("Auto", "Market to draw", options=["Auto"{"".join(f', "{r["name"]}"' for r in rows)}], tooltip="Auto picks the watchlist market whose name appears in this chart's ticker.")
rescale    = input.bool(true, "Match chart price at forecast start")
upCol   = input.color(color.new(#26a69a, 35), "Up")
dnCol   = input.color(color.new(#ef5350, 35), "Down")
bandCol = input.color(color.new(#7e57c2, 20), "Band")

L        = {L}
STEP_SEC = {step_sec}
var mName   = {_arr([r["name"] for r in rows], "string")}
var mAnchT  = {_arr([ms(r["anchor_t"]) for r in rows], "int")}
var mPrice  = {_arr([r["price"] for r in rows])}
var mMove   = {_arr([r["move"] * 100 for r in rows])}
var mPUp    = {_arr([r["p_up"] * 100 for r in rows])}
var zaBot   = {_arr([zone(r, "za", "bot") for r in rows])}
var zaTop   = {_arr([zone(r, "za", "top") for r in rows])}
var zaKind  = {_arr([zlabel(r, "za") for r in rows], "string")}
var zaP     = {_arr([r["p_za"] * 100 for r in rows])}
var zbBot   = {_arr([zone(r, "zb", "bot") for r in rows])}
var zbTop   = {_arr([zone(r, "zb", "top") for r in rows])}
var zbKind  = {_arr([zlabel(r, "zb") for r in rows], "string")}
var zbP     = {_arr([r["p_zb"] * 100 for r in rows])}
var fT  = {_arr([ms(t) for r in rows for t in r["fc"]["time"]], "int")}
var fO  = {_arr(flat("open"))}
var fH  = {_arr(flat("high"))}
var fL  = {_arr(flat("low"))}
var fC  = {_arr(flat("close"))}
var fLo = {_arr(flat("p10"))}
var fHi = {_arr(flat("p90"))}
"""]
    lines.append("""
// Which watchlist market is this chart?
var int cur = -1
if barstate.isfirst
    for m = 0 to array.size(mName) - 1
        nm = array.get(mName, m)
        if (forceMkt == "Auto" and str.contains(str.upper(syminfo.ticker), nm)) or forceMkt == nm
            cur := m
            break

// This chart's close on the forecast's anchor bar, for rescaling.
var float chartAnchor = na
if cur >= 0
    aT = array.get(mAnchT, cur)
    if time <= aT
        chartAnchor := close
// Bar spacing measured from the chart itself (Resin's timeframe.in_seconds() defaults to 1 day).
barSec = math.min(time - time[1], time[1] - time[2], time[2] - time[3]) / 1000

pct(v) => na(v) ? "-" : str.tostring(v, "#") + "%"
mv(v) => (v >= 0 ? "+" : "") + str.tostring(v, "#.##") + "%"
zoneTxt(kind, bot, top, p) => na(bot) ? "none" : kind + " " + str.tostring(bot, format.mintick) + "-" + str.tostring(top, format.mintick) + "  " + pct(p)

if barstate.islast
    if showTable
        pos = tablePos == "Top left" ? position.top_left : tablePos == "Bottom right" ? position.bottom_right : tablePos == "Bottom left" ? position.bottom_left : position.top_right
        n = array.size(mName)
        tb = table.new(pos, 6, n + 2, bgcolor=color.new(color.black, 15), border_width=1, border_color=color.new(color.gray, 70))
        hdr = color.new(#7e57c2, 0)
        table.cell(tb, 0, 0, "Kronos Radar " + timeframe.period, text_color=color.white, bgcolor=hdr, text_size=size.small)
        table.cell(tb, 1, 0, "Bias", text_color=color.white, bgcolor=hdr, text_size=size.small)
        table.cell(tb, 2, 0, "Exp. move", text_color=color.white, bgcolor=hdr, text_size=size.small)
        table.cell(tb, 3, 0, "P(up)", text_color=color.white, bgcolor=hdr, text_size=size.small)
        table.cell(tb, 4, 0, "Zone above  P(touch)", text_color=color.white, bgcolor=hdr, text_size=size.small)
        table.cell(tb, 5, 0, "Zone below  P(touch)", text_color=color.white, bgcolor=hdr, text_size=size.small)
        for m = 0 to n - 1
            pu = array.get(mPUp, m)
            bias = pu >= 65 ? "Bullish" : pu <= 35 ? "Bearish" : "Neutral"
            bc = pu >= 65 ? color.new(#26a69a, 0) : pu <= 35 ? color.new(#ef5350, 0) : color.gray
            rowBg = m == cur ? color.new(#7e57c2, 60) : na
            table.cell(tb, 0, m + 1, array.get(mName, m), text_color=color.white, bgcolor=rowBg, text_size=size.small, text_halign=text.align_left)
            table.cell(tb, 1, m + 1, bias, text_color=bc, bgcolor=rowBg, text_size=size.small)
            table.cell(tb, 2, m + 1, mv(array.get(mMove, m)), text_color=bc, bgcolor=rowBg, text_size=size.small)
            table.cell(tb, 3, m + 1, pct(pu), text_color=color.white, bgcolor=rowBg, text_size=size.small)
            table.cell(tb, 4, m + 1, zoneTxt(array.get(zaKind, m), array.get(zaBot, m), array.get(zaTop, m), array.get(zaP, m)), text_color=color.new(#ef5350, 0), bgcolor=rowBg, text_size=size.small)
            table.cell(tb, 5, m + 1, zoneTxt(array.get(zbKind, m), array.get(zbBot, m), array.get(zbTop, m), array.get(zbP, m)), text_color=color.new(#26a69a, 0), bgcolor=rowBg, text_size=size.small)
        lastT = array.get(fT, array.size(fT) - 1)
        note = "made MADE · " + str.tostring(L) + " bars" + (not na(barSec) and barSec != STEP_SEC ? " · switch chart to INTERVAL" : "") + (time > lastT ? " · EXPIRED, re-run" : "")
        table.cell(tb, 0, n + 1, note, text_color=color.gray, text_size=size.tiny, text_halign=text.align_left)

    if showRadarLabel
        txt = "Kronos Radar " + timeframe.period
        for m = 0 to array.size(mName) - 1
            pu = array.get(mPUp, m)
            txt += "\n" + array.get(mName, m) + "  " + (pu >= 65 ? "Bullish" : pu <= 35 ? "Bearish" : "Neutral") + " " + mv(array.get(mMove, m)) + "  P(up) " + pct(pu) + "  above: " + zoneTxt(array.get(zaKind, m), array.get(zaBot, m), array.get(zaTop, m), array.get(zaP, m)) + "  below: " + zoneTxt(array.get(zbKind, m), array.get(zbBot, m), array.get(zbTop, m), array.get(zbP, m))
        label.new(bar_index, high, txt, style=label.style_label_left, color=color.new(color.black, 15), textcolor=color.white, size=size.small, textalign=text.align_left)
    if cur >= 0
        k = rescale and not na(chartAnchor) ? chartAnchor / array.get(mPrice, cur) : 1.0
        base = cur * L
        t0 = array.get(fT, base)
        tEnd = array.get(fT, base + L - 1)
        halfW = int(STEP_SEC * 1000 * 0.35)
        if showZones
            if not na(array.get(zaBot, cur))
                box.new(array.get(mAnchT, cur), array.get(zaTop, cur) * k, tEnd, array.get(zaBot, cur) * k, xloc=xloc.bar_time, border_color=color.new(#ef5350, 50), bgcolor=color.new(#ef5350, 85), text=array.get(zaKind, cur) + " above · P(touch) " + pct(array.get(zaP, cur)), text_color=color.new(#ef5350, 0), text_size=size.small, text_halign=text.align_right)
            if not na(array.get(zbBot, cur))
                box.new(array.get(mAnchT, cur), array.get(zbTop, cur) * k, tEnd, array.get(zbBot, cur) * k, xloc=xloc.bar_time, border_color=color.new(#26a69a, 50), bgcolor=color.new(#26a69a, 85), text=array.get(zbKind, cur) + " below · P(touch) " + pct(array.get(zbP, cur)), text_color=color.new(#26a69a, 0), text_size=size.small, text_halign=text.align_right)
        for i = 0 to L - 1
            t = array.get(fT, base + i)
            o = array.get(fO, base + i) * k
            c = array.get(fC, base + i) * k
            if showFc
                col = c >= o ? upCol : dnCol
                line.new(t, array.get(fH, base + i) * k, t, array.get(fL, base + i) * k, xloc=xloc.bar_time, color=col)
                box.new(t - halfW, math.max(o, c), t + halfW, math.min(o, c), xloc=xloc.bar_time, border_color=col, bgcolor=col)
            if showBand and i > 0
                tp = array.get(fT, base + i - 1)
                line.new(tp, array.get(fHi, base + i - 1) * k, t, array.get(fHi, base + i) * k, xloc=xloc.bar_time, color=bandCol, style=line.style_dotted)
                line.new(tp, array.get(fLo, base + i - 1) * k, t, array.get(fLo, base + i) * k, xloc=xloc.bar_time, color=bandCol, style=line.style_dotted)
""".replace("MADE", made).replace("INTERVAL", interval))
    return "".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", default=DEFAULT_MARKETS,
                    help='Comma list of HEATCHARTING_NAME=YAHOO_TICKER (default: "%(default)s")')
    ap.add_argument("--interval", default="15m", choices=list(INTERVALS))
    ap.add_argument("--lookback", type=int, default=400)
    ap.add_argument("--pred-len", type=int, default=48, help="Forecast horizon in bars (max 120)")
    ap.add_argument("--samples", type=int, default=16, help="Sample paths per market (P(up) and P(touch) resolution)")
    ap.add_argument("--model", default="small", choices=list(MODELS))
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.pred_len = min(a.pred_len, 120)
    markets = [tuple(s.split("=", 1)) for s in a.markets.split(",") if "=" in s]
    markets = [(n.strip().upper(), y.strip()) for n, y in markets]

    print(f"Kronos Radar: {len(markets)} markets, {a.interval}, {a.pred_len} bars, {a.samples} paths each")
    rows = run_radar(markets, a.interval, a.lookback, a.pred_len, a.samples, a.model, a.temperature, a.top_p)

    print(f"\n{'Market':<8} {'Close':>12} {'Move':>8} {'P(up)':>6}  {'Zone above':<28} {'Zone below':<28}")
    for r in sorted(rows, key=lambda r: -abs(r["p_up"] - 0.5)):
        za = f'{r["za"]["kind"]} {r["za"]["bot"]:.2f}-{r["za"]["top"]:.2f} {r["p_za"]:.0%}' if r["za"] else "none"
        zb = f'{r["zb"]["kind"]} {r["zb"]["bot"]:.2f}-{r["zb"]["top"]:.2f} {r["p_zb"]:.0%}' if r["zb"] else "none"
        print(f'{r["name"]:<8} {r["price"]:>12.2f} {r["move"]:>+8.2%} {r["p_up"]:>6.0%}  {za:<28} {zb:<28}')

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"kronos_radar_{a.interval}.pine")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(build_pine(rows, a.interval, a.model, a.samples))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
