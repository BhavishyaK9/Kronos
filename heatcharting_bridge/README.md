# Kronos → HeatCharting (Pine Script bridge)

Runs a Kronos forecast and writes a Pine Script v5 indicator that draws the
forecast candles and a 10–90% range band to the right of the last bar on a
HeatCharting chart.

## Run

```bash
python heatcharting_bridge/kronos_to_pine.py --symbol BTC-USD --interval 1h
```

| HeatCharting market | `--symbol` (Yahoo) |
|---|---|
| BTCUSDT / ETHUSDT | `BTC-USD` / `ETH-USD` |
| XAUUSD (gold) | `GC=F` (futures, so leave "Match chart price" on) |
| NIFTY 50 | `^NSEI` |
| US stocks | `AAPL`, `NVDA`, … |

Options: `--interval 1m|5m|15m|30m|1h|1d`, `--pred-len` (max 120), `--samples`
(more paths give a steadier median and band but take longer),
`--model mini|small|base`.

Output goes to `heatcharting_bridge/out/<symbol>_<interval>.pine`, with a
`.csv` of the same forecast next to it.

## Put it on HeatCharting

1. Open the chart for the same market and the **same timeframe** as `--interval`.
2. Click **Pine Editor** in the bottom bar, paste the `.pine` file, then click **Add to chart**.
3. The indicator's inputs can switch the candles or band on and off, change
   colours, and turn **Match chart price** on or off. That setting scales the
   forecast so it starts at this chart's own close.

## Limits

- The forecast is a snapshot. The chart label says **Forecast expired** once the
  last forecast bar has passed. Re-run the script to refresh it.
- Candles are the median of the sample paths. The band is the 10th–90th
  percentile of the paths' closes. This is model output, not a trading signal.
- Kronos-small on CPU takes about 1.5 minutes for 48 bars × 8 paths.
