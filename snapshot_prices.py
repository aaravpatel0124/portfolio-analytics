"""
Save 10 years of daily adjusted prices to data/prices_snapshot.csv.

The live site uses Yahoo Finance first. Yahoo sometimes blocks cloud servers like Render,
so the app falls back to this file. Run it on your Mac now and then (Yahoo works there),
then push the file to GitHub:

    python snapshot_prices.py
    git add data/prices_snapshot.csv && git commit -m "Price snapshot" && git push
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

from main import ASSETS

out = Path(__file__).parent / "data" / "prices_snapshot.csv"
prices = {}
for t in ASSETS:
    h = yf.Ticker(t).history(period="10y", auto_adjust=True)
    if h.empty:
        raise SystemExit(f"No data for {t}. Try again in a few minutes.")
    prices[t] = h["Close"]
df = pd.DataFrame(prices).dropna()
df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
df.index.name = "date"
out.parent.mkdir(exist_ok=True)
df.round(4).to_csv(out)
print(f"Saved {len(df)} days ({df.index[0].date()} to {df.index[-1].date()}) to {out}")
