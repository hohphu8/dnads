#!/usr/bin/env python3
"""
Real-world Case #2: Historical Crypto Market Analog & Crash Detector (Binance Public API -> dnads CLI).

Fetches real closed daily OHLCV bars from Binance public API (no API key required) for major coins,
drops the still-open current day bar, writes `/tmp/crypto_real.csv`, imports into `/tmp/crypto_real.dnad`,
and runs `dnads` analytics:
  - `dnads anomaly --mode parent` (automatically surfaces real historical crash / rally days)
  - `dnads anomaly --mode centroid` (most extreme regime days)
  - `dnads search` (exact historical market analog search)
  - `dnads compare` (exact structural diff between dates)

Supports two feature modes:
  --mode prices   Normalized cumulative price index (day 0 = 100.0 for each asset).
  --mode returns  Daily log-returns (%) + 14-day rolling volatility (%) for market-regime analogs.

Note: On a small 20-dim fully-dense table where every dimension changes every day, `.dnad` metadata
overhead is larger than raw f32 bytes; compression shines on high-dimensional or sparse/branching workloads.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone

SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT",
    "LTCUSDT", "LINKUSDT", "BCHUSDT", "TRXUSDT", "XLMUSDT",
    "ETCUSDT", "ATOMUSDT", "DOGEUSDT", "SOLUSDT", "DOTUSDT",
    "AVAXUSDT", "UNIUSDT", "NEARUSDT", "AAVEUSDT", "SUIUSDT",
]

BINANCE_HOSTS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
]


def fetch_daily_closes(symbol: str, limit: int = 1000):
    last_err = None
    for host in BINANCE_HOSTS:
        url = f"{host}/api/v3/klines?symbol={symbol}&interval=1d&limit={limit}"
        req = urllib.request.Request(url, headers={"User-Agent": "dnads-demo/1.2"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
            # Drop the final candle because today's daily bar may still be open/incomplete.
            closed_rows = rows[:-1] if len(rows) > 1 else rows
            out = {}
            for r in closed_rows:
                day = datetime.fromtimestamp(r[0] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                out[day] = float(r[4])  # close price
            return out
        except Exception as e:
            last_err = e
    raise last_err


def fetch_csv(csv_path: str, mode: str = "prices"):
    print(f"Fetching real closed daily closes from Binance for {len(SYMBOLS)} assets (mode={mode})...")
    series = {}
    for sym in SYMBOLS:
        try:
            data = fetch_daily_closes(sym, limit=1000)
            if len(data) >= 300:
                series[sym.replace("USDT", "")] = data
        except Exception as e:
            print(f"  skipping {sym}: {e}")

    if len(series) < 5:
        print("error: could not fetch enough market series (check network access)", file=sys.stderr)
        sys.exit(1)

    common_days = sorted(set.intersection(*(set(d.keys()) for d in series.values())))
    assets = sorted(series.keys())
    print(f"Aligned {len(common_days)} closed trading days ({common_days[0]} -> {common_days[-1]}) x {len(assets)} assets.")

    if mode == "returns":
        # Regime feature vector: daily log-return (%) + 14-day rolling volatility (%) per asset
        log_rets = {a: [] for a in assets}
        for i in range(1, len(common_days)):
            d_prev, d_cur = common_days[i - 1], common_days[i]
            for a in assets:
                p0, p1 = series[a][d_prev], series[a][d_cur]
                log_rets[a].append(100.0 * math.log(max(p1, 1e-12) / max(p0, 1e-12)))

        win = 14
        cols = [f"ret_{a}" for a in assets] + [f"vol14_{a}" for a in assets]
        with open(csv_path, "w") as f:
            f.write("date," + ",".join(cols) + "\n")
            for idx in range(win - 1, len(common_days) - 1):
                day = common_days[idx + 1]
                r_vals = [log_rets[a][idx] for a in assets]
                v_vals = []
                for a in assets:
                    w = log_rets[a][idx - win + 1 : idx + 1]
                    mu = sum(w) / win
                    var = sum((x - mu) ** 2 for x in w) / win
                    v_vals.append(math.sqrt(var))
                f.write(day + "," + ",".join(f"{v:.4f}" for v in (r_vals + v_vals)) + "\n")
    else:
        day0 = common_days[0]
        base_prices = {a: series[a][day0] for a in assets}
        with open(csv_path, "w") as f:
            f.write("date," + ",".join(assets) + "\n")
            for day in common_days:
                vals = [100.0 * series[a][day] / base_prices[a] for a in assets]
                f.write(day + "," + ",".join(f"{v:.4f}" for v in vals) + "\n")
    print(f"Wrote real market CSV ({mode}) to {csv_path}\n")


def analyze_csv(csv_path: str, dnad_path: str):
    dnads_bin = os.path.join(os.path.dirname(__file__), "..", "target", "release", "dnads")
    if not os.path.exists(dnads_bin):
        dnads_bin = "dnads"

    cmds = [
        [dnads_bin, "import", "csv", csv_path, "--out", dnad_path],
        [dnads_bin, "stats", dnad_path],
        [dnads_bin, "anomaly", dnad_path, "--mode", "parent", "--top", "10"],
        [dnads_bin, "anomaly", dnad_path, "--mode", "centroid", "--top", "5"],
        [dnads_bin, "search", dnad_path, "latest", "--top", "5"],
        [dnads_bin, "compare", dnad_path, "0", "latest", "--top-diffs", "6"],
    ]
    for cmd in cmds:
        print(f"$ {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print()


def main():
    parser = argparse.ArgumentParser(description="Real-world crypto market demo for dnads CLI")
    parser.add_argument("--mode", choices=["prices", "returns"], default="prices", help="Feature representation")
    parser.add_argument("--fetch-only", action="store_true", help="Only fetch market data into CSV")
    parser.add_argument("--analyze-only", action="store_true", help="Only run dnads analysis on existing CSV")
    parser.add_argument("--csv", default="/tmp/crypto_real.csv", help="Path to market CSV")
    parser.add_argument("--out", default="/tmp/crypto_real.dnad", help="Path to output .dnad file")
    args = parser.parse_args()

    if not args.analyze_only:
        fetch_csv(args.csv, mode=args.mode)
    if not args.fetch_only:
        analyze_csv(args.csv, args.out)


if __name__ == "__main__":
    main()
