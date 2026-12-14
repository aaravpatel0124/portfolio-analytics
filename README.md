# Portfolio Analytics

Black-Litterman builder, portfolio builder, optimization, backtest, risk and ETF dashboards for
SPY, QQQ, VTI, BND and GLD. Works as a public website (home page at /) and as FINOS Workspace
widgets (widgets.json), from the same code.

Run on your Mac:

    cd ~/portfolio-analytics
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python snapshot_prices.py          # saves backup prices to data/prices_snapshot.csv
    uvicorn main:app --port 5050

Render: Web Service, Python 3, build `pip install -r requirements.txt`,
start `uvicorn main:app --host 0.0.0.0 --port $PORT`.

Prices come from Yahoo Finance. If Yahoo blocks the server, the app uses data/prices_snapshot.csv
and says so in the top bar. Refresh the snapshot by rerunning snapshot_prices.py and pushing.
