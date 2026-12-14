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

## Kronos Radar (companion to Flow Radar)

```bash
python heatcharting_bridge/kronos_radar.py --interval 15m
```

Runs Kronos on a watchlist (default BTCUSDT, ETHUSDT, SOLUSDT, XAUUSD, NIFTY;
change it with `--markets "NAME=YAHOO,..."`) and writes
`out/kronos_radar_<interval>.pine`. On HeatCharting it shows a table with each
market's bias, expected move, P(up), and the nearest unmitigated order block
or FVG above and below price, with P(touch): the share of Kronos sample paths
that reach that zone within the horizon. On whichever watchlist market the chart
shows, it also draws the forecast and the two zones. If the table doesn't
appear, turn on **Also show radar as a label** in the indicator's inputs.

Zones come from simple textbook rules, not Flow Radar's own algorithm.
A zone right next to price will show a P(touch) near 100%.
CPU time: about 17 minutes for 5 markets × 16 paths × 48 bars.

## Check a script in HeatCharting's engine before pasting

HeatCharting runs Pine on Resin 0.2.2 (`@nullarch/resin`). To compile-check and
dry-run a generated script:

```bash
npm i --ignore-scripts @nullarch/resin@0.2.2
node node_modules/@nullarch/resin/bin/resin.mjs check heatcharting_bridge/out
```

The scripts avoid `timeframe.in_seconds()`, which returns one day in Resin 0.2.2
whatever the chart's timeframe. They measure bar spacing from the chart's own
bar times instead.
