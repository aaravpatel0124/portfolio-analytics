
import time
import json
import os
import base64
from pathlib import Path

from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize

app = FastAPI(title="Portfolio Analytics Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ASSETS = ["SPY", "QQQ", "VTI", "BND", "GLD"]
RISK_FREE_RATE = 0.04

# Backtest settings
BT_HISTORY = "10y"
BT_LOOKBACK = 756
BT_REBALANCE = 63
BT_COST = 0.0010

WIDGETS = {
    "etf_snapshot": {
        "name": "ETF Market & Portfolio Overview",
        "description": "Historical ETF prices, returns and equal-weight portfolio metrics",
        "category": "Portfolio Analytics",
        "type": "html",
        "endpoint": "etf_snapshot",
        "gridData": {"w": 20, "h": 12}
    },
    "optimization_dashboard": {
        "name": "Portfolio Optimization & Strategy Comparison",
        "description": "Minimum variance, maximum Sharpe and equal-weight portfolios with allocations, risk metrics and efficient frontier",
        "category": "Portfolio Analytics",
        "type": "html",
        "endpoint": "optimization_dashboard",
        "gridData": {"w": 40, "h": 22},
        "source": "Yahoo Finance historical adjusted prices",
        "raw": True
    },
    "backtest_dashboard": {
        "name": "Backtest & Out-of-Sample Validation",
        "description": "Walk-forward backtest of optimized portfolios versus SPY and a 60/40 portfolio, with rebalancing and transaction costs",
        "category": "Portfolio Analytics",
        "type": "html",
        "endpoint": "backtest_dashboard",
        "gridData": {"w": 40, "h": 26},
        "source": "Yahoo Finance historical adjusted prices",
        "raw": True
    },
    "portfolio_builder": {
        "name": "Interactive Portfolio Builder",
        "description": "Set an investment mandate, get an optimized recommendation, and compare it with your own portfolio and a benchmark",
        "category": "Portfolio Analytics",
        "type": "html",
        "endpoint": "portfolio_builder",
        "gridData": {"w": 40, "h": 32},
        "source": "Yahoo Finance historical adjusted prices",
        "raw": False
    },
    "bl_builder": {
        "name": "Black-Litterman Portfolio Builder",
        "description": "Blend market-implied returns with your own views and confidence levels, then build an optimized portfolio from the result",
        "category": "Portfolio Analytics",
        "type": "html",
        "endpoint": "bl_builder",
        "gridData": {"w": 40, "h": 40},
        "source": "Yahoo Finance historical adjusted prices",
        "raw": False
    },
    "retail_alt_data": {
        "name": "Retail Alt-Data & KPI Tracker",
        "description": "ANF, LULU and AEO: Google Trends search momentum, markdown intensity and SEC gross margin in FINOS Perspective",
        "category": "Equity Research",
        "type": "html",
        "endpoint": "retail_alt_data",
        "gridData": {"w": 40, "h": 36},
        "source": "SEC EDGAR, Google Trends, retailer catalog snapshots",
        "raw": False
    },
    "risk_dashboard": {
        "name": "Risk Analytics",
        "description": "Sortino, VaR, CVaR, beta, rolling volatility, correlation matrix and drawdown analysis",
        "category": "Portfolio Analytics",
        "type": "html",
        "endpoint": "risk_dashboard",
        "gridData": {"w": 40, "h": 28},
        "source": "Yahoo Finance historical adjusted prices",
        "raw": True
    }
}
ROUTES = {
    "/",
    "/health",
    "/widgets.json",
    "/apps.json",
    "/etf_snapshot",
    "/optimization_dashboard",
    "/optimization_data",
    "/backtest_dashboard",
    "/backtest_data",
    "/builder_data",
    "/builder_metrics",
    "/builder_optimize",
    "/portfolio_builder",
    "/risk_dashboard",
    "/bl_builder",
    "/retail_alt_data",
    "/risk_data",
}


@app.middleware("http")
async def check_routes(request: Request, call_next):
    if request.method != "OPTIONS" or request.url.path in ROUTES:
        return await call_next(request)
    return Response(status_code=404)


@app.get("/widgets.json")
def widgets():
    return WIDGETS


@app.get("/apps.json")
def apps():
    return []


@app.get("/health")
def health():
    return {"ok": True}


TRACKER_PUBLIC_URL = os.environ.get("TRACKER_PUBLIC_URL", "https://aaravpatel0124.github.io/retail-alt-data-tracker/")
HOME_CARDS = [
    ("bl_builder", "BL", "Black-Litterman Builder",
     "Start from market-implied returns, add your own views with a confidence level, and build an optimized portfolio from the blend."),
    ("portfolio_builder", "BLD", "Interactive Portfolio Builder",
     "Set a mandate with sliders, get an optimized recommendation, and compare it with your own portfolio and the S&P 500."),
    ("optimization_dashboard", "OPT", "Optimization & Strategy Comparison",
     "Minimum variance, maximum Sharpe and equal-weight portfolios, with the efficient frontier."),
    ("backtest_dashboard", "BT", "Backtest & Out-of-Sample Validation",
     "Walk-forward test with quarterly rebalancing and trading costs, against SPY and 60/40."),
    ("risk_dashboard", "RISK", "Risk Analytics",
     "Sortino, VaR, CVaR, beta, rolling volatility, correlations and drawdowns."),
    ("etf_snapshot", "ETF", "ETF Market Overview",
     "Prices, returns and an equal-weight portfolio for SPY, QQQ, VTI, BND and GLD."),
]


@app.get("/", response_class=HTMLResponse)
def home(theme: str = "dark"):
    try:
        get_portfolio_data("5y")      # loads prices so the source line below is accurate
    except HTTPException:
        pass
    cards = "".join(
        f'<a class="hcard" href="/{ep}?theme={theme}"><span class="fn">{code}</span><b>{name}</b><p>{desc}</p></a>'
        for ep, code, name, desc in HOME_CARDS
    )
    cards += (f'<a class="hcard" href="{TRACKER_PUBLIC_URL}"><span class="fn">ALT</span><b>Retail Alt-Data &amp; KPI Tracker</b>'
              '<p>ANF, LULU and AEO: search momentum, markdowns and reported gross margin (opens the tracker site).</p></a>')
    body = f"""
<style>
.hgrid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:12px; margin-top:14px; }}
.hcard {{ display:block; background:var(--card); border:1px solid var(--bd); padding:14px 16px; color:var(--text); text-decoration:none; }}
.hcard:hover {{ border-color:var(--amber); }}
.hcard b {{ display:block; margin:8px 0 4px; font-size:13px; }}
.hcard p {{ margin:0; color:var(--mut); }}
.hcard:first-child {{ border-color:var(--amber); }}
</style>
<h2 style="margin:6px 0 2px">Portfolio Analytics</h2>
<p class="muted" style="margin:0">Five ETFs (SPY, QQQ, VTI, BND, GLD) with daily adjusted prices. Pick a tool.
Prices: {DATA_SOURCE["label"]}{", through " + DATA_SOURCE["as_of"] if DATA_SOURCE["as_of"] else ""}. Educational use only, not investment advice.</p>
<div class="hgrid">{cards}</div>"""
    return make_page(theme, body, "HOME", "Portfolio Analytics")


# ------------------------------------------
# MARKET DATA (CACHED FOR 30 MINUTES)
# ------------------------------------------

_cache = {}
CACHE_SECONDS = 1800


SNAPSHOT = Path(__file__).parent / "data" / "prices_snapshot.csv"
DATA_SOURCE = {"label": "Yahoo Finance (live)", "as_of": None}
PERIOD_DAYS = {"1y": 366, "2y": 731, "3y": 1096, "5y": 1827, "10y": 3653}


def _live_prices(period):
    price_data = {}
    for ticker in ASSETS:
        history = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        if history.empty:
            raise RuntimeError(f"no data for {ticker}")
        price_data[ticker] = history["Close"]
    prices = pd.DataFrame(price_data).dropna()
    prices.index = pd.to_datetime(prices.index).tz_localize(None).normalize()
    return prices


def _snapshot_prices(period):
    """Backup prices saved by snapshot_prices.py, used when Yahoo blocks the server."""
    if not SNAPSHOT.exists():
        return None
    prices = pd.read_csv(SNAPSHOT, index_col=0, parse_dates=True)[ASSETS].dropna()
    start = prices.index[-1] - pd.Timedelta(days=PERIOD_DAYS.get(period, 1827))
    return prices[prices.index >= start]


def get_portfolio_data(period="5y"):
    cached = _cache.get(period)

    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1], cached[2]

    try:
        prices = _live_prices(period)
        DATA_SOURCE.update(label="Yahoo Finance (live)", as_of=str(prices.index[-1].date()))
    except Exception:
        prices = _snapshot_prices(period)
        if prices is None or prices.empty:
            if cached:          # keep serving the last good data rather than failing
                return cached[1], cached[2]
            raise HTTPException(status_code=503, detail="Market data unavailable (Yahoo Finance did not respond and no saved snapshot exists)")
        DATA_SOURCE.update(label="Saved snapshot (Yahoo unavailable)", as_of=str(prices.index[-1].date()))

    if len(prices) < 252:
        raise HTTPException(
            status_code=503,
            detail="Insufficient historical data"
        )

    returns = prices.pct_change().dropna()

    _cache[period] = (time.time(), prices, returns)

    return prices, returns


# ------------------------------------------
# PORTFOLIO CALCULATIONS
# ------------------------------------------

def portfolio_metrics(weights, mean_returns, covariance):
    annual_return = float(np.dot(weights, mean_returns))

    annual_volatility = float(
        np.sqrt(weights.T @ covariance @ weights)
    )

    sharpe = (
        (annual_return - RISK_FREE_RATE) / annual_volatility
        if annual_volatility > 0 else 0
    )

    return {
        "return": annual_return,
        "volatility": annual_volatility,
        "sharpe": float(sharpe)
    }


def solve_min_variance(covariance, start=None):
    n = covariance.shape[0]
    initial = np.ones(n) / n if start is None else start

    result = minimize(
        lambda w: w.T @ covariance @ w,
        initial,
        method="SLSQP",
        bounds=tuple((0.0, 1.0) for _ in range(n)),
        constraints=[
            {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        ],
        options={"maxiter": 2000, "ftol": 1e-12}
    )

    return result


def solve_max_sharpe(mean_returns, covariance, start=None):
    n = len(mean_returns)
    initial = np.ones(n) / n if start is None else start

    result = minimize(
        lambda w: -(
            np.dot(w, mean_returns) - RISK_FREE_RATE
        ) / np.sqrt(max(w.T @ covariance @ w, 1e-12)),
        initial,
        method="SLSQP",
        bounds=tuple((0.0, 1.0) for _ in range(n)),
        constraints=[
            {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        ],
        options={"maxiter": 2000, "ftol": 1e-12}
    )

    return result


def optimize_portfolio(mean_returns, covariance):
    minimum_variance = solve_min_variance(covariance)
    maximum_sharpe = solve_max_sharpe(
        mean_returns, covariance
    )

    if not minimum_variance.success:
        raise HTTPException(
            status_code=500,
            detail="Minimum variance optimization failed"
        )

    if not maximum_sharpe.success:
        raise HTTPException(
            status_code=500,
            detail="Maximum Sharpe optimization failed"
        )

    return minimum_variance.x, maximum_sharpe.x


def calculate_frontier(mean_returns, covariance, points=40):
    n = len(mean_returns)
    bounds = tuple((0.0, 1.0) for _ in range(n))

    min_weights, _ = optimize_portfolio(
        mean_returns, covariance
    )

    min_return = float(np.dot(min_weights, mean_returns))
    max_return = float(np.max(mean_returns))

    targets = np.linspace(min_return, max_return, points)
    frontier = []

    previous_weights = min_weights.copy()

    for target in targets:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {
                "type": "eq",
                "fun": lambda w, t=target:
                    np.dot(w, mean_returns) - t
            }
        ]

        result = minimize(
            lambda w: w.T @ covariance @ w,
            previous_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 2000, "ftol": 1e-10}
        )

        if result.success:
            previous_weights = result.x.copy()

            volatility = float(
                np.sqrt(result.x.T @ covariance @ result.x)
            )

            frontier.append({
                "return": float(
                    np.dot(result.x, mean_returns)
                ),
                "volatility": volatility
            })

    return frontier


def get_optimization_results():
    prices, returns = get_portfolio_data("5y")

    mean_returns = returns.mean().values * 252
    covariance = returns.cov().values * 252

    min_weights, max_weights = optimize_portfolio(
        mean_returns, covariance
    )

    equal_weights = np.ones(len(ASSETS)) / len(ASSETS)

    strategies = {
        "Minimum Variance": min_weights,
        "Maximum Sharpe": max_weights,
        "Equal Weighted": equal_weights
    }

    portfolios = {}

    for name, weights in strategies.items():
        metrics = portfolio_metrics(
            weights, mean_returns, covariance
        )

        metrics["allocations"] = {
            ticker: float(weight)
            for ticker, weight in zip(ASSETS, weights)
        }

        portfolios[name] = metrics

    frontier = calculate_frontier(
        mean_returns, covariance
    )

    asset_statistics = {}

    for i, ticker in enumerate(ASSETS):
        asset_statistics[ticker] = {
            "expected_return": float(mean_returns[i]),
            "volatility": float(
                np.sqrt(covariance[i, i])
            )
        }

    return {
        "assets": ASSETS,
        "risk_free_rate": RISK_FREE_RATE,
        "observations": len(returns),
        "start_date": str(prices.index[0].date()),
        "end_date": str(prices.index[-1].date()),
        "portfolios": portfolios,
        "asset_statistics": asset_statistics,
        "efficient_frontier": frontier,
        "methodology": {
            "data": "Yahoo Finance adjusted historical prices",
            "period": "5 years",
            "expected_returns": "Historical arithmetic daily mean annualized by 252",
            "covariance": "Historical daily covariance annualized by 252",
            "constraints": "Long-only, fully invested, 0%-100% individual weights",
            "optimization": "SciPy SLSQP",
            "rebalancing": "Static optimized weights for the estimation period"
        }
    }


# ------------------------------------------
# WALK-FORWARD BACKTEST
# ------------------------------------------

BT_STRATEGIES = {
    "Minimum Variance": {
        "kind": "min_var",
        "rebalance": True
    },
    "Maximum Sharpe": {
        "kind": "max_sharpe",
        "rebalance": True
    },
    "Equal Weighted": {
        "kind": "equal",
        "rebalance": True
    },
    "S&P 500 (SPY)": {
        "kind": "fixed",
        "weights": {"SPY": 1.0},
        "rebalance": False
    },
    "60/40 (SPY/BND)": {
        "kind": "fixed",
        "weights": {"SPY": 0.6, "BND": 0.4},
        "rebalance": True
    }
}


def series_metrics(values, years):
    values = np.asarray(values, dtype=float)
    daily = np.diff(values) / values[:-1]

    cagr = float(values[-1] ** (1 / years) - 1)

    volatility = float(
        daily.std(ddof=1) * np.sqrt(252)
    )

    excess = float(
        daily.mean() * 252 - RISK_FREE_RATE
    )

    sharpe = (
        excess / volatility
        if volatility > 0 else 0.0
    )

    running_max = np.maximum.accumulate(values)
    max_drawdown = float(
        (values / running_max - 1).min()
    )

    return {
        "total_return": float(values[-1] - 1),
        "cagr": cagr,
        "volatility": volatility,
        "sharpe": float(sharpe),
        "max_drawdown": max_drawdown
    }


def run_backtest():
    prices, returns = get_portfolio_data(BT_HISTORY)

    R = returns.values
    dates = returns.index
    T, n = R.shape

    start = BT_LOOKBACK

    if T < start + 2 * BT_REBALANCE:
        raise HTTPException(
            status_code=503,
            detail="Not enough history for the walk-forward backtest"
        )

    names = list(BT_STRATEGIES.keys())

    value = {s: 1.0 for s in names}
    curves = {s: [1.0] for s in names}
    held = {s: np.zeros(n) for s in names}
    turnover_total = {s: 0.0 for s in names}
    rebalance_count = {s: 0 for s in names}
    weight_history = {s: [] for s in names}
    last_targets = {
        s: np.ones(n) / n for s in names
    }

    for t in range(start, T):
        first_day = t == start
        due = (t - start) % BT_REBALANCE == 0

        optimizer_inputs = None

        if due:
            window = R[t - BT_LOOKBACK:t]

            mu = window.mean(axis=0) * 252
            cov = np.cov(window.T) * 252

            optimizer_inputs = (mu, cov)

        for s in names:
            config = BT_STRATEGIES[s]

            rebalance_today = (
                first_day or (config["rebalance"] and due)
            )

            if rebalance_today:
                if config["kind"] == "min_var":
                    result = solve_min_variance(
                        optimizer_inputs[1],
                        last_targets[s]
                    )

                    target = (
                        result.x if result.success
                        else last_targets[s]
                    )

                elif config["kind"] == "max_sharpe":
                    result = solve_max_sharpe(
                        optimizer_inputs[0],
                        optimizer_inputs[1],
                        last_targets[s]
                    )

                    target = (
                        result.x if result.success
                        else last_targets[s]
                    )

                elif config["kind"] == "equal":
                    target = np.ones(n) / n

                else:
                    target = np.array([
                        config["weights"].get(a, 0.0)
                        for a in ASSETS
                    ])

                target = np.clip(target, 0, None)
                target = target / target.sum()

                # Initial investment: 100% one-way turnover.
                # Subsequent rebalancing: half the sum of
                # absolute weight changes.
                if first_day:
                    turnover = 1.0
                else:
                    turnover = 0.5 * float(
                        np.abs(target - held[s]).sum()
                    )

                value[s] *= (1 - BT_COST * turnover)

                turnover_total[s] += turnover
                rebalance_count[s] += 1

                held[s] = target
                last_targets[s] = target

                weight_history[s].append(target.copy())

            day_return = float(held[s] @ R[t])
            value[s] *= (1 + day_return)

            # Allow portfolio weights to drift with market returns.
            held[s] = (
                held[s] * (1 + R[t]) / (1 + day_return)
            )

            curves[s].append(value[s])

    years = (T - start) / 252

    oos_dates = [
        str(d.date()) for d in dates[start:]
    ]

    strategies = {}

    for s in names:
        metrics = series_metrics(curves[s], years)

        metrics["annual_turnover"] = (
            turnover_total[s] / years
        )

        metrics["rebalances"] = rebalance_count[s]

        history = np.array(weight_history[s])

        metrics["average_allocation"] = {
            ticker: float(history[:, i].mean())
            for i, ticker in enumerate(ASSETS)
        }

        strategies[s] = metrics

    return {
        "assets": ASSETS,
        "risk_free_rate": RISK_FREE_RATE,
        "start_date": oos_dates[0],
        "end_date": oos_dates[-1],
        "observations": T - start,
        "years": years,
        "lookback_days": BT_LOOKBACK,
        "rebalance_days": BT_REBALANCE,
        "transaction_cost_bps": BT_COST * 10000,
        "strategies": strategies,
        "dates": oos_dates,
        "curves": {
            s: [float(v) for v in curves[s][1:]]
            for s in names
        }
    }


_bt_cache = {}


def get_backtest_results():
    cached = _bt_cache.get("bt")

    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1]

    result = run_backtest()

    _bt_cache["bt"] = (time.time(), result)

    return result


# ------------------------------------------
# SVG HELPERS
# ------------------------------------------

def svg_axes(
    palette, width, height, left, right, top, bottom,
    xmin, xmax, ymin, ymax, x_fmt, y_fmt,
    x_label, y_label, x_ticks=None
):
    """Grid lines, tick labels and axis titles."""

    def x_pos(v):
        return (
            left
            + (v - xmin) / (xmax - xmin)
            * (width - left - right)
        )

    def y_pos(v):
        return (
            height - bottom
            - (v - ymin) / (ymax - ymin)
            * (height - top - bottom)
        )

    out = ""

    for v in np.linspace(ymin, ymax, 6):
        y = y_pos(v)

        out += (
            f'<line x1="{left}" y1="{y:.1f}" '
            f'x2="{width-right}" y2="{y:.1f}" '
            f'stroke="{palette["border"]}" stroke-width="1"/>'
            f'<text x="{left-8}" y="{y+4:.1f}" '
            f'fill="{palette["muted"]}" font-size="10" '
            f'text-anchor="end">{y_fmt(v)}</text>'
        )

    if x_ticks is None:
        x_ticks = [
            (v, x_fmt(v))
            for v in np.linspace(xmin, xmax, 6)
        ]

    for v, label in x_ticks:
        x = x_pos(v)

        out += (
            f'<line x1="{x:.1f}" y1="{height-bottom}" '
            f'x2="{x:.1f}" y2="{height-bottom+4}" '
            f'stroke="{palette["muted"]}"/>'
            f'<text x="{x:.1f}" y="{height-bottom+17}" '
            f'fill="{palette["muted"]}" font-size="10" '
            f'text-anchor="middle">{label}</text>'
        )

    out += (
        f'<line x1="{left}" y1="{height-bottom}" '
        f'x2="{width-right}" y2="{height-bottom}" '
        f'stroke="{palette["muted"]}"/>'
        f'<line x1="{left}" y1="{top}" '
        f'x2="{left}" y2="{height-bottom}" '
        f'stroke="{palette["muted"]}"/>'
        f'<text x="{(left+width-right)/2}" y="{height-6}" '
        f'fill="{palette["muted"]}" text-anchor="middle" '
        f'font-size="12">{x_label}</text>'
        f'<text x="14" y="{(top+height-bottom)/2}" '
        f'fill="{palette["muted"]}" font-size="12" '
        f'transform="rotate(-90 14 '
        f'{(top+height-bottom)/2})" '
        f'text-anchor="middle">{y_label}</text>'
    )

    return out, x_pos, y_pos


POINT_COLORS = {
    "Minimum Variance": "#e3ad48",
    "Maximum Sharpe": "#32b887",
    "Equal Weighted": "#d17ac2",
    "S&P 500 (SPY)": "#45a5e8",
    "60/40 (SPY/BND)": "#9db4c0"
}


def legend_html(names):
    return "".join(
        f'<span><i style="background:{POINT_COLORS[n]}"></i>{n}</span>'
        for n in names
    )


# ------------------------------------------
# ETF OVERVIEW WIDGET
# ------------------------------------------

@app.get("/etf_snapshot", response_class=HTMLResponse)
def etf_snapshot(theme: str = "dark"):
    prices, returns = get_portfolio_data("5y")

    portfolio_returns = returns.mean(axis=1)
    cumulative = (1 + portfolio_returns).cumprod()

    annual_return = float(
        cumulative.iloc[-1] ** (
            252 / len(portfolio_returns)
        ) - 1
    )

    volatility = float(
        portfolio_returns.std() * np.sqrt(252)
    )

    sharpe = (
        (annual_return - RISK_FREE_RATE) / volatility
        if volatility > 0 else 0
    )

    drawdown = cumulative / cumulative.cummax() - 1
    max_drawdown = float(drawdown.min())

    cards = [
        ("Annualized Return (CAGR)", signed(annual_return)),
        ("Annualized Volatility", f"{volatility:.2%}"),
        ("Sharpe Ratio", f"{sharpe:.2f}"),
        ("Maximum Drawdown", signed(max_drawdown))
    ]

    card_html = "".join(
        f'<div class="card"><div class="muted">{name}</div>'
        f'<div class="value">{value}</div></div>'
        for name, value in cards
    )

    rows = ""

    for ticker in ASSETS:
        close = prices[ticker].dropna()

        latest = float(close.iloc[-1])
        daily = float(
            close.iloc[-1] / close.iloc[-2] - 1
        )
        total = float(
            close.iloc[-1] / close.iloc[0] - 1
        )

        rows += (
            f"<tr><td><b>{ticker}</b></td>"
            f"<td>${latest:,.2f}</td>"
            f"<td>{signed(daily)}</td>"
            f"<td>{signed(total)}</td></tr>"
        )

    body = f"""
    <h2>ETF Market & Portfolio Overview</h2>

    <div class="grid">{card_html}</div>

    <h3>ETF Market Overview</h3>

    <table>
        <tr>
            <th>Asset</th>
            <th>Price</th>
            <th>Daily Return</th>
            <th>5Y Return</th>
        </tr>
        {rows}
    </table>

    <p class="muted">
        Five-year historical adjusted prices.
        Equal-weighted, daily-rebalanced portfolio.
        Return shown is the compound annual growth rate
        (geometric); the optimization widget shows arithmetic
        expected returns, so the two differ slightly.
        Risk-free rate assumption: 4%.
    </p>
    """

    return make_page(theme, body, "ETF", "Market Overview")


# ------------------------------------------
# OPTIMIZATION JSON ENDPOINT
# ------------------------------------------

@app.get("/optimization_data")
def optimization_data():
    return get_optimization_results()


# ------------------------------------------
# OPTIMIZATION DASHBOARD WIDGET
# ------------------------------------------

@app.get("/optimization_dashboard")
def optimization_dashboard(
    theme: str = "dark",
    raw: bool = False
):
    data = get_optimization_results()

    if raw:
        rows = []

        for strategy, metrics in data["portfolios"].items():
            for ticker, weight in metrics["allocations"].items():
                rows.append({
                    "strategy": strategy,
                    "asset": ticker,
                    "allocation": round(weight * 100, 3),
                    "expected_return": round(
                        metrics["return"] * 100, 3
                    ),
                    "volatility": round(
                        metrics["volatility"] * 100, 3
                    ),
                    "sharpe_ratio": round(
                        metrics["sharpe"], 4
                    )
                })

        return JSONResponse(content=rows)

    palette = get_palette(theme)
    portfolios = data["portfolios"]
    frontier = data["efficient_frontier"]

    cards = ""

    for name, metrics in portfolios.items():
        cards += f"""
        <div class="card">
            <div class="muted">{name}</div>
            <div class="value">{metrics['return']:.2%}</div>
            <div class="muted">
                Expected annualized return (arithmetic)
            </div>
            <div class="stats">
                <span>Volatility: {metrics['volatility']:.2%}</span>
                <span>Sharpe: {metrics['sharpe']:.2f}</span>
            </div>
        </div>
        """

    allocation_rows = ""

    for ticker in ASSETS:
        allocation_rows += f"<tr><td><b>{ticker}</b></td>"

        for name in portfolios:
            weight = portfolios[name]["allocations"][ticker]
            allocation_rows += f"<td>{weight:.1%}</td>"

        allocation_rows += "</tr>"

    width, height = 760, 360
    left, right, top, bottom = 62, 30, 20, 50

    vols = [
        p["volatility"] for p in frontier
    ]
    rets = [
        p["return"] for p in frontier
    ]

    vols += [
        p["volatility"] for p in portfolios.values()
    ]
    rets += [
        p["return"] for p in portfolios.values()
    ]

    xpad = (max(vols) - min(vols)) * 0.06 or 0.01
    ypad = (max(rets) - min(rets)) * 0.08 or 0.01

    xmin, xmax = min(vols) - xpad, max(vols) + xpad
    ymin, ymax = min(rets) - ypad, max(rets) + ypad

    axes, x_pos, y_pos = svg_axes(
        palette, width, height, left, right, top, bottom,
        xmin, xmax, ymin, ymax,
        lambda v: f"{v:.1%}",
        lambda v: f"{v:.1%}",
        "Annualized Volatility",
        "Annualized Return"
    )

    path = " ".join(
        f"{x_pos(p['volatility']):.1f},"
        f"{y_pos(p['return']):.1f}"
        for p in frontier
    )

    chart = (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="Efficient frontier">'
        f'{axes}'
        f'<polyline points="{path}" fill="none" '
        f'stroke="#45a5e8" stroke-width="3" '
        f'stroke-linejoin="round"/>'
    )

    for name, metrics in portfolios.items():
        x = x_pos(metrics["volatility"])
        y = y_pos(metrics["return"])
        color = POINT_COLORS[name]

        if x > width * 0.72:
            label_x, anchor = x - 12, "end"
        else:
            label_x, anchor = x + 12, "start"

        chart += (
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" '
            f'fill="{color}" stroke="{palette["text"]}" '
            f'stroke-width="1.5"/>'
            f'<text x="{label_x:.1f}" y="{y+22:.1f}" '
            f'fill="{palette["text"]}" font-size="11" '
            f'text-anchor="{anchor}">{name}</text>'
        )

    chart += "</svg>"

    body = f"""
    <h2>Portfolio Optimization & Strategy Comparison</h2>

    <div class="muted">
        Historical estimates |
        {data['start_date']} to {data['end_date']}
        | {data['observations']} daily observations
    </div>

    <div class="grid">{cards}</div>

    <h3>Efficient Frontier</h3>
    <div class="chart">{chart}</div>
    <div class="legend">{legend_html(portfolios.keys())}</div>

    <h3>Asset Allocation Comparison</h3>

    <table>
        <tr>
            <th>Asset</th>
            <th>Minimum Variance</th>
            <th>Maximum Sharpe</th>
            <th>Equal Weighted</th>
        </tr>
        {allocation_rows}
    </table>

    <h3>Investment Methodology</h3>

    <div class="method">
        <p><b>Universe:</b> SPY, QQQ, VTI, BND, GLD</p>
        <p><b>Expected returns:</b> Historical arithmetic daily
        returns annualized by 252.</p>
        <p><b>Risk model:</b> Historical covariance annualized by 252.</p>
        <p><b>Risk-free rate:</b> 4% assumed.</p>
        <p><b>Constraints:</b> Long-only, fully invested,
        individual weights between 0% and 100%.</p>
        <p><b>Solver:</b> SciPy SLSQP.</p>
    </div>

    <p class="muted">
        Important: These are historical in-sample estimates,
        not forecasts. Results are sensitive to the estimation
        period and expected-return assumptions. No transaction
        costs or taxes are included. See the Backtest widget for
        out-of-sample results.
    </p>
    """

    return make_page(theme, body, "OPT", "Mean-Variance Optimizer")


# ------------------------------------------
# BACKTEST JSON ENDPOINT
# ------------------------------------------

@app.get("/backtest_data")
def backtest_data():
    data = get_backtest_results()

    summary = {
        k: v for k, v in data.items()
        if k not in ("dates", "curves")
    }

    return summary


# ------------------------------------------
# BACKTEST DASHBOARD WIDGET
# ------------------------------------------

@app.get("/backtest_dashboard")
def backtest_dashboard(
    theme: str = "dark",
    raw: bool = False
):
    data = get_backtest_results()
    strategies = data["strategies"]

    if raw:
        rows = []

        for name, m in strategies.items():
            rows.append({
                "strategy": name,
                "period": (
                    f"{data['start_date']} to {data['end_date']}"
                ),
                "total_return": round(
                    m["total_return"] * 100, 2
                ),
                "cagr": round(m["cagr"] * 100, 2),
                "volatility": round(
                    m["volatility"] * 100, 2
                ),
                "sharpe_ratio": round(m["sharpe"], 3),
                "max_drawdown": round(
                    m["max_drawdown"] * 100, 2
                ),
                "annual_turnover": round(
                    m["annual_turnover"] * 100, 1
                ),
                "average_allocation_pct": {
                    t: round(w * 100, 1)
                    for t, w in m["average_allocation"].items()
                }
            })

        return JSONResponse(content=rows)

    palette = get_palette(theme)
    names = list(strategies.keys())

    # Identify best result in each metric.
    def best(key, highest=True):
        values = {
            n: strategies[n][key] for n in names
        }

        return (max if highest else min)(
            values, key=values.get
        )

    best_cagr = best("cagr")
    best_sharpe = best("sharpe")
    best_dd = best("max_drawdown")
    best_vol = best("volatility", highest=False)

    def cell(text, bold):
        return (
            f"<td><b>{text}</b></td>"
            if bold else f"<td>{text}</td>"
        )

    metric_rows = ""

    for n in names:
        m = strategies[n]

        metric_rows += (
            f'<tr><td><i class="dot" style="background:'
            f'{POINT_COLORS[n]}"></i>{n}</td>'
            + cell(signed(m['total_return'], "{:.1%}"), False)
            + cell(signed(m['cagr']), n == best_cagr)
            + cell(f"{m['volatility']:.2%}", n == best_vol)
            + cell(f"{m['sharpe']:.2f}", n == best_sharpe)
            + cell(signed(m['max_drawdown'], "{:.1%}"), n == best_dd)
            + cell(f"{m['annual_turnover']:.0%}", False)
            + "</tr>"
        )

    # Average allocations.
    allocation_rows = ""

    for ticker in ASSETS:
        allocation_rows += f"<tr><td><b>{ticker}</b></td>"

        for n in ("Minimum Variance", "Maximum Sharpe"):
            weight = strategies[n]["average_allocation"][ticker]
            allocation_rows += f"<td>{weight:.1%}</td>"

        allocation_rows += "</tr>"

    # Growth of $10,000 chart.
    width, height = 760, 360
    left, right, top, bottom = 70, 30, 20, 50

    dates = data["dates"]
    count = len(dates)

    step = max(1, count // 300)
    indices = list(range(0, count, step))

    if indices[-1] != count - 1:
        indices.append(count - 1)

    scale = 10000

    all_values = [
        v * scale
        for n in names
        for v in data["curves"][n]
    ]

    ymin = min(all_values + [scale]) * 0.97
    ymax = max(all_values) * 1.03

    year_ticks = []
    last_year = None

    for i, d in enumerate(dates):
        year = d[:4]

        if year != last_year:
            year_ticks.append((i, year))
            last_year = year

    # Drop a partial first year if its label would overlap the next one.
    if len(year_ticks) > 1 and year_ticks[1][0] < count * 0.06:
        year_ticks = year_ticks[1:]

    if len(year_ticks) > 8:
        keep = int(np.ceil(len(year_ticks) / 8))
        year_ticks = year_ticks[::keep]

    axes, x_pos, y_pos = svg_axes(
        palette, width, height, left, right, top, bottom,
        0, count - 1, ymin, ymax,
        lambda v: "",
        lambda v: f"${v:,.0f}",
        "Out-of-sample period",
        "Growth of $10,000",
        x_ticks=year_ticks
    )

    chart = (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="Backtest growth of $10,000">'
        f'{axes}'
    )

    for n in names:
        series = data["curves"][n]

        points = " ".join(
            f"{x_pos(i):.1f},"
            f"{y_pos(series[i] * scale):.1f}"
            for i in indices
        )

        dash = (
            ' stroke-dasharray="6 4"'
            if n in (
                "S&P 500 (SPY)",
                "60/40 (SPY/BND)"
            )
            else ""
        )

        chart += (
            f'<polyline points="{points}" fill="none" '
            f'stroke="{POINT_COLORS[n]}" stroke-width="2.2" '
            f'stroke-linejoin="round"{dash}/>'
        )

    chart += "</svg>"

    # Plain-language performance takeaway.
    sharpe_opt = strategies["Maximum Sharpe"]
    spy = strategies["S&P 500 (SPY)"]

    if sharpe_opt["sharpe"] > spy["sharpe"]:
        verdict = (
            "Maximum Sharpe beat SPY on risk-adjusted return "
            "(Sharpe) out of sample in this window."
        )
    else:
        verdict = (
            "Maximum Sharpe did not beat SPY on risk-adjusted "
            "return (Sharpe) out of sample in this window."
        )

    body = f"""
    <h2>Backtest & Out-of-Sample Validation</h2>

    <div class="muted">
        Walk-forward test |
        {data['start_date']} to {data['end_date']}
        | {data['observations']} trading days
        ({data['years']:.1f} years)
    </div>

    <h3>Performance Summary</h3>

    <table>
        <tr>
            <th>Strategy</th>
            <th>Total Return</th>
            <th>CAGR</th>
            <th>Volatility</th>
            <th>Sharpe</th>
            <th>Max Drawdown</th>
            <th>Annual Turnover</th>
        </tr>
        {metric_rows}
    </table>

    <p class="muted">
        Bold = best in column. All results are net of
        {data['transaction_cost_bps']:.0f} bps transaction costs.
        {verdict}
    </p>

    <h3>Growth of $10,000</h3>
    <div class="chart">{chart}</div>
    <div class="legend">{legend_html(names)}</div>

    <h3>Average Allocation Across Rebalances</h3>

    <table>
        <tr>
            <th>Asset</th>
            <th>Minimum Variance</th>
            <th>Maximum Sharpe</th>
        </tr>
        {allocation_rows}
    </table>

    <h3>Backtest Methodology</h3>

    <div class="method">
        <p><b>Walk-forward:</b> At each rebalance, weights are
        optimized using only the prior {data['lookback_days']}
        trading days (about 3 years), then held out of sample.</p>

        <p><b>Rebalancing:</b> Every {data['rebalance_days']}
        trading days (about quarterly). SPY is buy-and-hold.</p>

        <p><b>Transaction costs:</b> {data['transaction_cost_bps']:.0f}
        bps per unit of one-way turnover, including the initial
        investment.</p>

        <p><b>Benchmarks:</b> SPY and a 60% SPY / 40% BND portfolio
        rebalanced on the same schedule.</p>

        <p><b>Constraints:</b> Long-only, fully invested.
        Sharpe = (mean annualized daily return - 4%) / volatility.</p>
    </div>

    <p class="muted">
        Important: Past performance does not predict future results.
        This is one historical path over a single market regime.
        Taxes and bid-ask spreads beyond the stated cost are not
        modeled. Data is adjusted for dividends and splits.
    </p>
    """

    return make_page(theme, body, "BT", "Walk-Forward Backtest")

# ------------------------------------------
# INTERACTIVE PORTFOLIO BUILDER
# ------------------------------------------

_builder_cache = {}


def get_builder_inputs():
    cached = _builder_cache.get("inputs")

    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1], cached[2], cached[3], cached[4]

    prices, returns = get_portfolio_data("5y")

    mu = returns.mean().values * 252
    cov = returns.cov().values * 252
    frontier = calculate_frontier(mu, cov)
    dates = (str(prices.index[0].date()), str(prices.index[-1].date()))

    _builder_cache["inputs"] = (time.time(), mu, cov, frontier, dates)

    return mu, cov, frontier, dates


@app.get("/builder_data")
def builder_data():
    mu, cov, frontier, _ = get_builder_inputs()

    return {
        "assets": ASSETS,
        "risk_free_rate": RISK_FREE_RATE,
        "mean_returns": mu.tolist(),
        "covariance": cov.tolist(),
        "efficient_frontier": frontier,
    }


@app.get("/portfolio_builder", response_class=HTMLResponse)
def portfolio_builder(theme: str = "dark"):
    mu, cov, frontier, dates = get_builder_inputs()
    _, returns = get_portfolio_data("5y")

    ms = solve_max_sharpe(mu, cov)
    if not ms.success:
        raise HTTPException(500, "Maximum Sharpe optimization failed")

    ms_metrics = portfolio_metrics(ms.x, mu, cov)

    payload = {
        "assets": ASSETS,
        "rf": RISK_FREE_RATE,
        "mu": [float(x) for x in mu],
        "cov": [[float(x) for x in row] for row in cov],
        "frontier": frontier,
        "asset_stats": [
            {
                "asset": a,
                "ret": float(mu[i]),
                "vol": float(np.sqrt(cov[i, i])),
            }
            for i, a in enumerate(ASSETS)
        ],
        "max_sharpe": {
            **ms_metrics,
            "weights": [float(x) for x in ms.x],
        },
        # Daily returns, used in the page for Sortino, drawdown and VaR.
        "returns": np.round(returns[ASSETS].values, 6).tolist(),
        "start": dates[0],
        "end": dates[1],
    }

    data_json = json.dumps(payload).replace("</", "<\\/")

    body = (
        BUILDER_HTML
        .replace("__BUILDER_CSS__", BUILDER_CSS)
        .replace("__SHARED_JS__", SHARED_JS)
        .replace("__DATA__", data_json)
    )

    return make_page(theme, body, "PORT", "Portfolio Construction")


BUILDER_CSS = r"""
<style>
    .topbar {display:flex; justify-content:space-between; align-items:baseline; gap:12px; flex-wrap:wrap}
    .goal {display:flex; gap:0; margin-bottom:10px; border:1px solid var(--bd); width:fit-content; max-width:100%; flex-wrap:wrap}
    .goal .seg {background:transparent; color:var(--mut); margin:0; border-right:1px solid var(--bd); padding:9px 14px}
    .goal .seg:last-child {border-right:0}
    .goal .seg.on {background:var(--amber); color:#000}
    .mandate {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:1px; background:var(--bd); border:1px solid var(--bd)}
    .mandate.two {grid-template-columns:repeat(2,minmax(0,1fr)); margin-top:10px}
    .fld {background:var(--card); padding:10px 14px; display:flex; flex-direction:column; gap:8px; min-width:0}
    .fld > span:first-child {font-size:10px; letter-spacing:.1em; text-transform:uppercase; color:var(--mut); display:flex; justify-content:space-between}
    .fld > span:first-child b {color:var(--amber)}
    .fld select {background:var(--bg); color:var(--text); border:1px solid var(--bd); padding:6px 8px; font-family:inherit; font-size:12px; width:100%}
    .mandate-actions {display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin:10px 0}
    .rationale {border-left:3px solid #32b887; background:var(--card); padding:10px 12px; font-size:12px; line-height:1.6}
    .rationale::before {content:"WHY THIS PORTFOLIO  "; color:#32b887; font-weight:700; font-size:10px; letter-spacing:.1em}
    table.cmp th .sw {display:inline-block; width:9px; height:9px; margin-right:6px}
    table.cmp tr.sec td {background:var(--bar); color:var(--mut); font-size:10px; letter-spacing:.1em; text-transform:uppercase; font-weight:700}
    table.cmp td.best {font-weight:700}
    .pass {color:var(--up); font-weight:700}
    .fail {color:var(--down); font-weight:700}
    .cols {display:grid; grid-template-columns:minmax(280px,360px) minmax(0,1fr); gap:22px; align-items:start}
    .col {min-width:0}
    .allocation-row {display:grid; grid-template-columns:44px 1fr 56px; gap:10px; align-items:center; margin:11px 0}
    .allocation-row input {width:100%}
    .allocation-row .pct {text-align:right}
    .warn {color:var(--amber); font-size:11px; min-height:16px; margin:6px 0}
    input[type=range] {accent-color:var(--amber)}
    button {background:var(--amber); color:#000; border:0; padding:8px 12px; margin:2px 6px 2px 0; cursor:pointer; font-family:inherit; font-weight:700; font-size:11px; letter-spacing:.04em; text-transform:uppercase}
    button.ghost {background:transparent; color:var(--text); border:1px solid var(--bd)}
    button:hover {opacity:.85}
    button:disabled {opacity:.4; cursor:default}
    .tip {position:absolute; pointer-events:none; display:none; background:var(--bg); border:1px solid var(--amber); padding:6px 9px; font-size:11px; white-space:nowrap; z-index:5}
    .bar {height:6px; background:var(--bd); min-width:40px; text-align:left}
    .bar > div {height:100%}
    .proj-head {display:flex; justify-content:space-between; align-items:flex-end; gap:12px; flex-wrap:wrap; margin-bottom:10px}
    .proj-stats {display:flex; gap:1px; background:var(--bd); border:1px solid var(--bd); flex-wrap:wrap}
    .proj-stats div {background:var(--card); padding:8px 14px; min-width:150px}
    .proj-stats .k {display:block; font-size:10px; letter-spacing:.1em; text-transform:uppercase; color:var(--mut)}
    .proj-stats .v {display:block; font-size:18px; font-weight:700; margin-top:3px}
    @media(max-width:900px) {
        .cols {grid-template-columns:1fr}
        .mandate {grid-template-columns:repeat(2,minmax(0,1fr))}
    }
</style>
"""


SHARED_JS = r"""
// ---------- small math helpers ----------

function normCdf(x) {
    const t = 1 / (1 + 0.2316419 * Math.abs(x));
    const d = 0.3989423 * Math.exp(-x * x / 2);
    const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
    return x > 0 ? 1 - p : p;
}

function pRet(wt) { let r = 0; for (let i = 0; i < N; i++) r += wt[i] * MU[i]; return r; }
function pVar(wt) {
    let v = 0;
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) v += wt[i] * COV[i][j] * wt[j];
    return Math.max(v, 0);
}
function pVol(wt) { return Math.sqrt(pVar(wt)); }
function pSharpe(wt) { const v = pVol(wt); return v > 0 ? (pRet(wt) - RF) / v : 0; }

// Gauss-Jordan elimination. Returns null if the system is singular.
function solveLinear(M, b) {
    const n = b.length;
    const a = M.map((row, i) => row.concat([b[i]]));
    for (let c = 0; c < n; c++) {
        let p = c;
        for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
        if (Math.abs(a[p][c]) < 1e-12) return null;
        [a[c], a[p]] = [a[p], a[c]];
        for (let r = 0; r < n; r++) {
            if (r === c) continue;
            const f = a[r][c] / a[c][c];
            if (f === 0) continue;
            for (let k = c; k <= n; k++) a[r][k] -= f * a[c][k];
        }
    }
    return a.map((row, i) => row[n] / row[i]);
}

// ---------- exact Markowitz solver ----------
// Minimize w'Σw  subject to  sum(w) = 1,  lo <= w <= hi,  and MU'w = target (if target is not null).
// The answer always has each weight either at a limit or "free". We try every pattern
// (3^N of them, 243 for 5 ETFs), solve the free weights exactly with the KKT equations,
// and keep the lowest-variance pattern that respects every limit.
function qpMinVar(lo, hi, target) {
    const eqs = [A.map(() => 1)], rhs = [1];
    if (target !== null) { eqs.push(MU.slice()); rhs.push(target); }
    const m = eqs.length;
    let best = null, bestV = Infinity;
    const total = Math.pow(3, N);
    const wt = new Array(N);

    for (let code = 0; code < total; code++) {
        let c = code, skip = false;
        const F = [];
        for (let i = 0; i < N; i++) {
            const s = c % 3; c = (c - s) / 3;
            if (s === 0) F.push(i);
            else if (s === 1) wt[i] = lo[i];
            else { if (hi[i] - lo[i] < 1e-12) { skip = true; break; } wt[i] = hi[i]; }
        }
        if (skip) continue;

        const isFree = new Array(N).fill(false);
        F.forEach(i => { isFree[i] = true; });
        const r = rhs.map((v, k) => {
            let s = v;
            for (let i = 0; i < N; i++) if (!isFree[i]) s -= eqs[k][i] * wt[i];
            return s;
        });

        const nf = F.length;
        if (nf === 0) {
            if (!r.every(v => Math.abs(v) < 1e-9)) continue;
        } else {
            const size = nf + m;
            const K = [], b = [];
            for (let a = 0; a < nf; a++) {
                const row = new Array(size).fill(0);
                for (let bb = 0; bb < nf; bb++) row[bb] = 2 * COV[F[a]][F[bb]];
                for (let k = 0; k < m; k++) row[nf + k] = eqs[k][F[a]];
                K.push(row);
                let s = 0;
                for (let j = 0; j < N; j++) if (!isFree[j]) s += COV[F[a]][j] * wt[j];
                b.push(-2 * s);
            }
            for (let k = 0; k < m; k++) {
                const row = new Array(size).fill(0);
                for (let a = 0; a < nf; a++) row[a] = eqs[k][F[a]];
                K.push(row);
                b.push(r[k]);
            }
            const sol = solveLinear(K, b);
            if (sol) {
                F.forEach((i, j) => { wt[i] = sol[j]; });
            } else if (nf === 1) {
                const x = r[0] / eqs[0][F[0]];
                if (!r.every((v, k) => Math.abs(eqs[k][F[0]] * x - v) < 1e-9)) continue;
                wt[F[0]] = x;
            } else continue;
        }

        let ok = true;
        for (let i = 0; i < N; i++) if (wt[i] < lo[i] - 1e-9 || wt[i] > hi[i] + 1e-9) { ok = false; break; }
        if (!ok) continue;
        const v = pVar(wt);
        if (v < bestV - 1e-14) { bestV = v; best = wt.slice(); }
    }
    return best ? best.map((v, i) => Math.min(Math.max(v, lo[i]), hi[i])) : null;
}

function bounds(M) {
    const lo = A.map((_, i) => i === BND ? M.minBnd : 0);
    const hi = A.map((_, i) => Math.max(M.maxW, lo[i]));
    return { lo: lo, hi: hi };
}

function feasibleLimits(lo, hi) {
    const sLo = lo.reduce((a, b) => a + b, 0), sHi = hi.reduce((a, b) => a + b, 0);
    return sLo <= 1 + 1e-9 && sHi >= 1 - 1e-9;
}

// Highest expected return possible: fill the best ETFs up to their caps.
function maxReturnPortfolio(lo, hi) {
    const wt = lo.slice();
    let left = 1 - wt.reduce((a, b) => a + b, 0);
    A.map((_, i) => i).sort((i, j) => MU[j] - MU[i]).forEach(i => {
        const add = Math.min(hi[i] - wt[i], left);
        if (add > 0) { wt[i] += add; left -= add; }
    });
    return wt;
}

function frontierPoints(lo, hi, points) {
    const mv = qpMinVar(lo, hi, null);
    if (!mv) return [];
    const r0 = pRet(mv), r1 = pRet(maxReturnPortfolio(lo, hi));
    const out = [{ ret: r0, vol: pVol(mv), w: mv }];
    for (let k = 1; k <= points; k++) {
        const t = r0 + (r1 - r0) * k / points;
        const wt = qpMinVar(lo, hi, t);
        if (wt) out.push({ ret: pRet(wt), vol: pVol(wt), w: wt });
    }
    return out;
}

// Max Sharpe along the frontier (golden-section search on target return).
function maxSharpe(lo, hi) {
    const mv = qpMinVar(lo, hi, null);
    if (!mv) return null;
    let a = pRet(mv), b = pRet(maxReturnPortfolio(lo, hi));
    const f = t => { const wt = qpMinVar(lo, hi, t); return wt ? pSharpe(wt) : -Infinity; };
    const g = (Math.sqrt(5) - 1) / 2;
    let c = b - g * (b - a), d = a + g * (b - a), fc = f(c), fd = f(d);
    for (let it = 0; it < 40 && b - a > 1e-7; it++) {
        if (fc > fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = f(c); }
        else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = f(d); }
    }
    let best = qpMinVar(lo, hi, (a + b) / 2) || mv;
    if (pSharpe(mv) > pSharpe(best)) best = mv;
    return best;
}

// Solve the chosen goal. Returns { w, feasible }.
function solveGoal(M) {
    const { lo, hi } = bounds(M);
    if (!feasibleLimits(lo, hi)) return null;
    const mv = qpMinVar(lo, hi, null);
    if (!mv) return null;
    const top = maxReturnPortfolio(lo, hi);

    if (goal === "sharpe") return { w: maxSharpe(lo, hi), feasible: true };

    if (goal === "minvol") {
        if (pRet(mv) >= M.tret - 1e-9) return { w: mv, feasible: true, slack: true };
        if (M.tret > pRet(top) + 1e-9) return { w: qpMinVar(lo, hi, pRet(top)) || top, feasible: false };
        return { w: qpMinVar(lo, hi, M.tret), feasible: true };
    }

    // Max return for target volatility.
    if (pVol(mv) > M.tvol + 1e-9) return { w: mv, feasible: false };
    const topW = qpMinVar(lo, hi, pRet(top)) || top;
    if (pVol(topW) <= M.tvol + 1e-9) return { w: topW, feasible: true, slack: true };
    let a = pRet(mv), b = pRet(top), bestW = mv;
    for (let it = 0; it < 50; it++) {
        const t = (a + b) / 2;
        const wt = qpMinVar(lo, hi, t);
        if (wt && pVol(wt) <= M.tvol) { a = t; bestW = wt; } else b = t;
    }
    return { w: bestW, feasible: true };
}

function stats(wt, H) {
    const r = pRet(wt), vol = pVol(wt);
    const sharpe = vol > 0 ? (r - RF) / vol : 0;

    // Replay the weights over the daily history.
    const R = D.returns, rfd = RF / 252, T = R.length;
    const daily = new Array(T);
    let wealth = 1, peak = 1, mdd = 0, dsum = 0, sum = 0;
    for (let t = 0; t < T; t++) {
        let x = 0;
        for (let i = 0; i < N; i++) x += wt[i] * R[t][i];
        daily[t] = x; sum += x;
        wealth *= 1 + x;
        if (wealth > peak) peak = wealth;
        const dd = wealth / peak - 1;
        if (dd < mdd) mdd = dd;
        const down = Math.min(x - rfd, 0);
        dsum += down * down;
    }
    const downDev = Math.sqrt(dsum / T) * Math.sqrt(252);
    const sortino = downDev > 0 ? (sum / T * 252 - RF) / downDev : 0;
    daily.sort((a, b) => a - b);
    const var95 = -daily[Math.floor(0.05 * T)];

    const g = r - vol * vol / 2, s = vol * Math.sqrt(H);
    return {
        ret: r, vol: vol, sharpe: sharpe, sortino: sortino, mdd: mdd, var95: var95,
        med: Math.exp(g * H), lo: Math.exp(g * H - 1.645 * s), hi: Math.exp(g * H + 1.645 * s),
        pLoss: s > 0 ? normCdf(-g * H / s) : (g < 0 ? 1 : 0)
    };
}

function checks(wt, s, M) {
    const out = [];
    if (goal === "maxret") out.push(["Volatility at or under " + pct(M.tvol, 1), s.vol <= M.tvol + 0.0005]);
    if (goal === "minvol") out.push(["Expected return at least " + pct(M.tret, 1), s.ret >= M.tret - 0.0005]);
    const capFor = i => i === BND ? Math.max(M.maxW, M.minBnd) : M.maxW;
    out.push(["No ETF above " + pct(M.maxW, 0), wt.every((v, i) => v <= capFor(i) + 0.0005)]);
    out.push(["BND at least " + pct(M.minBnd, 0), BND < 0 || wt[BND] >= M.minBnd - 0.0005]);
    out.push(["Meets the mandate", out.every(x => x[1])]);
    return out;
}

function renderComparison(M, cols) {
    const money = v => "$" + Math.round(v * 100000).toLocaleString("en-US");
    const k100 = v => "$" + Math.round(v * 100).toLocaleString("en-US") + "k";
    const pf = ok => ok ? '<span class="pass">PASS</span>' : '<span class="fail">FAIL</span>';
    const rows = [
        ["Expected return", s => pct(s.ret), "ret", true],
        ["Volatility", s => pct(s.vol), "vol", false],
        ["Sharpe ratio", s => s.sharpe.toFixed(2), "sharpe", true],
        ["Sortino ratio (historical)", s => s.sortino.toFixed(2), "sortino", true],
        ["Max drawdown (historical)", s => '<span class="neg">' + pct(s.mdd, 1) + "</span>", "mdd", true],
        ["1-day VaR 95%", s => pct(s.var95), "var95", false],
        ["$100k after " + M.H + "y (median)", s => money(s.med), "med", true],
        ["Range for 90% of outcomes", s => k100(s.lo) + " to " + k100(s.hi), null, null],
        ["Chance of a loss over " + M.H + "y", s => pct(s.pLoss, 0), "pLoss", false]
    ];
    let html = "<tr><th>Metric</th>" + cols.map(c =>
        `<th><span class="sw" style="background:${c.c}"></span>${c.name}</th>`).join("") + "</tr>";
    rows.forEach(([label, fmt, key, high]) => {
        let bestIdx = -1;
        if (key) {
            let bv = high ? -Infinity : Infinity;
            cols.forEach((c, i) => {
                if (!c.s) return;
                const v = c.s[key];
                if (high ? v > bv : v < bv) { bv = v; bestIdx = i; }
            });
        }
        html += `<tr><td>${label}</td>` + cols.map((c, i) =>
            c.s ? `<td class="${i === bestIdx ? "best" : ""}">${fmt(c.s)}</td>` : "<td>--</td>").join("") + "</tr>";
    });
    html += `<tr class="sec"><td colspan="${cols.length + 1}">Mandate check</td></tr>`;
    const K = cols.map(c => c.s ? checks(c.w, c.s, M) : null);
    const labels = checks(BENCH_W, cols[2].s, M).map(x => x[0]);
    labels.forEach((label, r) => {
        html += `<tr><td>${label}</td>` + K.map(k => k ? `<td>${pf(k[r][1])}</td>` : "<td>--</td>").join("") + "</tr>";
    });
    $("cmp-table").innerHTML = html;
}

// Forward-looking projection: lognormal median and 5th-95th percentile band.
function drawProjection(M) {
    const box = $("proj-chart");
    if (!rec) {
        box.innerHTML = '<div class="muted" style="padding:20px">No recommendation to project.</div>';
        $("proj-stats").innerHTML = ""; $("proj-note").textContent = "";
        return;
    }
    const series = [
        { w: rec.w, c: COL.rec, dash: "" },
        { w: BENCH_W, c: COL.bench, dash: ' stroke-dasharray="7 5"' }
    ];
    const H = M.H, start = 10000, z = 1.645, steps = Math.max(12, H * 12);
    series.forEach(sr => {
        const r = pRet(sr.w);
        sr.vol = pVol(sr.w);
        sr.g = r - sr.vol * sr.vol / 2;
        sr.pts = [];
        for (let k = 0; k <= steps; k++) {
            const t = H * k / steps, sd = sr.vol * Math.sqrt(t);
            sr.pts.push({ t: t, med: start * Math.exp(sr.g * t), lo: start * Math.exp(sr.g * t - z * sd), hi: start * Math.exp(sr.g * t + z * sd) });
        }
    });
    const all = series.flatMap(sr => sr.pts.flatMap(p => [p.lo, p.hi]));
    const ymin = Math.min(...all) * 0.97, ymax = Math.max(...all) * 1.03;
    const W = 760, Hh = 330, L = 86, R = 96, T = 16, B = 40;
    const x = t => L + t / H * (W - L - R);
    const y = v => Hh - B - (v - ymin) / (ymax - ymin) * (Hh - T - B);
    const money = v => "$" + Math.round(v).toLocaleString("en-US");

    let s = `<svg viewBox="0 0 ${W} ${Hh}" width="100%" role="img" aria-label="Projected growth" style="display:block">`;
    for (let i = 0; i <= 5; i++) {
        const v = ymin + i * (ymax - ymin) / 5;
        s += `<line x1="${L}" y1="${y(v)}" x2="${W - R}" y2="${y(v)}" stroke="rgba(128,128,128,0.22)"/>`;
        s += `<text x="${L - 8}" y="${y(v) + 4}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="end">${money(v)}</text>`;
    }
    let ticks;
    if (H <= 1) ticks = [0, 0.25, 0.5, 0.75, 1].map(t => [t, t === 0 ? "TODAY" : Math.round(t * 12) + "M"]);
    else {
        const every = H <= 5 ? 1 : H <= 10 ? 2 : 5;
        ticks = [];
        for (let t = 0; t <= H; t += every) ticks.push([t, t === 0 ? "TODAY" : t + "Y"]);
    }
    ticks.forEach(([t, lab]) => {
        s += `<line x1="${x(t)}" y1="${Hh - B}" x2="${x(t)}" y2="${Hh - B + 4}" stroke="currentColor" opacity="0.5"/>`;
        s += `<text x="${x(t)}" y="${Hh - B + 17}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="middle">${lab}</text>`;
    });
    s += `<line x1="${L}" y1="${Hh - B}" x2="${W - R}" y2="${Hh - B}" stroke="currentColor" opacity="0.5"/>`;
    s += `<line x1="${L}" y1="${T}" x2="${L}" y2="${Hh - B}" stroke="currentColor" opacity="0.5"/>`;
    s += `<line x1="${L}" y1="${y(start)}" x2="${W - R}" y2="${y(start)}" stroke="currentColor" opacity="0.35" stroke-dasharray="2 4"/>`;
    s += `<text x="12" y="${(T + Hh - B) / 2}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="middle" transform="rotate(-90 12 ${(T + Hh - B) / 2})">GROWTH OF $10,000</text>`;
    series.forEach(sr => {
        const up = sr.pts.map(p => x(p.t).toFixed(1) + "," + y(p.hi).toFixed(1));
        const dn = sr.pts.slice().reverse().map(p => x(p.t).toFixed(1) + "," + y(p.lo).toFixed(1));
        s += `<polygon points="${up.concat(dn).join(" ")}" fill="${sr.c}" opacity="0.13"/>`;
    });
    const ends = [];
    series.forEach(sr => {
        s += `<polyline points="${sr.pts.map(p => x(p.t).toFixed(1) + "," + y(p.med).toFixed(1)).join(" ")}" fill="none" stroke="${sr.c}" stroke-width="2.4"${sr.dash}/>`;
        const e = sr.pts[sr.pts.length - 1];
        ends.push({ y: y(e.med), v: e.med, c: sr.c });
    });
    ends.sort((a, b) => a.y - b.y);
    if (ends[1].y - ends[0].y < 14) { const mid = (ends[0].y + ends[1].y) / 2; ends[0].y = mid - 7; ends[1].y = mid + 7; }
    ends.forEach(l => { s += `<text x="${W - R + 8}" y="${l.y + 4}" fill="${l.c}" font-size="11" font-weight="700">${money(l.v)}</text>`; });
    box.innerHTML = s + "</svg>";

    const [rS, bS] = series;
    const rEnd = rS.pts[rS.pts.length - 1], bEnd = bS.pts[bS.pts.length - 1];
    let cov12 = 0;
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) cov12 += rS.w[i] * COV[i][j] * bS.w[j];
    const diffSd = Math.sqrt(Math.max(rS.vol * rS.vol + bS.vol * bS.vol - 2 * cov12, 0) * H);
    const pAhead = diffSd > 0 ? normCdf((rS.g - bS.g) * H / diffSd) : (rS.g >= bS.g ? 1 : 0);
    const pLoss = rS.vol > 0 ? normCdf(-rS.g * H / (rS.vol * Math.sqrt(H))) : 0;
    const hz = H + (H === 1 ? " year" : " years");
    $("proj-stats").innerHTML =
        `<div><span class="k">Recommended, ${hz}</span><span class="v pos">${money(rEnd.med)}</span></div>` +
        `<div><span class="k">S&amp;P 500, ${hz}</span><span class="v">${money(bEnd.med)}</span></div>` +
        `<div><span class="k">Chance rec. ends ahead</span><span class="v">${pct(pAhead, 0)}</span></div>` +
        `<div><span class="k">Chance rec. loses money</span><span class="v">${pct(pLoss, 0)}</span></div>`;
    $("proj-note").textContent =
        "Lines show the median outcome and shaded areas show where 90% of outcomes are expected to land, using the " +
        "expected returns and covariance shown above. In a bad case (5th percentile) the " +
        "recommendation ends near " + money(rEnd.lo) + " and the S&P 500 near " + money(bEnd.lo) +
        ". This is a statistical projection, not a forecast: real markets have fatter tails than this model assumes.";
}


"""


BUILDER_HTML = r"""
<div class="topbar">
    <h2>Portfolio Builder</h2>
    <span class="muted" id="builder-status"></span>
</div>
<p class="muted">
    HOW TO USE: pick an optimization goal, set your limits, and the optimizer solves for the exact weights.
    You can also click or drag on the efficient frontier chart to set the target. Then build your own below and
    compare yours, the recommendation and the S&amp;P 500 side by side.
</p>

<h3>Investment mandate</h3>
<div class="goal" id="goal">
    <button data-g="maxret" class="seg on">Max return for target volatility</button>
    <button data-g="minvol" class="seg">Min volatility for target return</button>
    <button data-g="sharpe" class="seg">Max Sharpe ratio</button>
</div>
<div class="mandate">
    <label class="fld" id="fld-vol"><span>Target volatility <b id="m-vol-l">12%</b></span>
        <input id="m-vol" type="range" min="3" max="25" step="0.5" value="12">
    </label>
    <label class="fld" id="fld-ret" style="display:none"><span>Target return <b id="m-ret-l">10%</b></span>
        <input id="m-ret" type="range" min="0" max="30" step="0.5" value="10">
    </label>
    <div class="fld" id="fld-shp" style="display:none"><span>Target</span>
        <span class="muted">None. Picks the best return per unit of risk.</span>
    </div>
    <label class="fld"><span>Investment horizon <b id="m-h-l">5 years</b></span>
        <input id="m-h" type="range" min="1" max="20" step="1" value="5">
    </label>
    <label class="fld"><span>Max allocation per ETF <b id="m-maxw-l">30%</b></span>
        <input id="m-maxw" type="range" min="20" max="100" step="5" value="30">
    </label>
    <label class="fld"><span>Min bond allocation (BND) <b id="m-bnd-l">10%</b></span>
        <input id="m-bnd" type="range" min="0" max="80" step="5" value="10">
    </label>
</div>
<div class="mandate two">
    <label class="fld"><span>Expected return assumption</span>
        <select id="p-assume">
            <option value="1" selected>Historical (last 5 years)</option>
            <option value="0.5">Conservative (50% shrink toward average)</option>
            <option value="0">Equal expected returns</option>
        </select>
    </label>
    <label class="fld"><span>Risk-free rate <b id="m-rf-l">4.00%</b></span>
        <input id="m-rf" type="range" min="0" max="8" step="0.25" value="4">
    </label>
</div>
<div class="mandate-actions">
    <button id="m-load" class="ghost">Copy recommendation to my sliders</button>
    <span id="m-status" class="muted"></span>
</div>
<div class="rationale" id="rationale"></div>

<h3>Portfolio comparison</h3>
<table id="cmp-table" class="cmp"></table>
<p class="muted">
    Expected return, volatility and Sharpe use the return assumption above and the historical covariance. Sortino,
    max drawdown and VaR replay each portfolio's weights over the actual daily history. Horizon rows assume a
    lognormal path, so treat them as a rough range, not a promise.
</p>

<div class="cols">
    <div class="col">
        <h3>My allocation</h3>
        <div id="allocation-controls"></div>
        <div id="constraint-warning" class="warn"></div>
        <button id="reset-button" class="ghost">Reset to equal weight</button>
    </div>

    <div class="col">
        <h3>Efficient frontier <span class="muted" style="text-transform:none;letter-spacing:0;font-weight:400">(click or drag to set the target)</span></h3>
        <div class="chart" id="frontier-wrap" style="position:relative; cursor:crosshair">
            <div id="frontier-chart"></div>
            <div id="tip" class="tip"></div>
        </div>
        <div class="legend">
            <span><i style="background:#45a5e8"></i>Efficient frontier</span>
            <span><i style="background:#e3ad48"></i>Mine</span>
            <span><i style="background:#32b887"></i>Recommended</span>
            <span><i style="background:#9db4c0"></i>S&amp;P 500</span>
            <span><i style="background:#d17ac2"></i>Max Sharpe (no limits)</span>
            <span><i style="background:#5b6b7a"></i>Single ETFs</span>
        </div>

        <h3>Weights</h3>
        <table id="compare-table"></table>
    </div>
</div>

<h3>Projected growth of $10,000: recommended vs S&amp;P 500</h3>
<div class="proj-head"><div class="proj-stats" id="proj-stats"></div></div>
<div class="chart"><div id="proj-chart"></div></div>
<div class="legend">
    <span><i style="background:#32b887"></i>Recommended (median)</span>
    <span><i style="background:#9db4c0"></i>S&amp;P 500 (median)</span>
    <span><i style="background:rgba(128,128,128,.35)"></i>Shaded: 90% of likely outcomes</span>
</div>
<p class="muted" id="proj-note"></p>

<p class="muted">
    Method: five years of adjusted ETF prices; covariance annualized from daily data; long-only, fully invested.
    The optimizer solves the Markowitz problem exactly: it tries every combination of which weights sit at a limit
    and which are free, solves each one as a small system of equations, and keeps the best one that meets every
    limit. The frontier on the chart has no weight limits, so a recommendation with limits can sit on or
    just inside it. Historical returns are not forecasts, and the
    optimizer leans toward whatever did best in this window, which is why the weight limits and the return
    assumption matter.
</p>

__BUILDER_CSS__

<script>
const D = __DATA__;
const A = D.assets;
const N = A.length;
const BND = A.indexOf("BND");
const $ = id => document.getElementById(id);
const pct = (v, d) => (v * 100).toFixed(d === undefined ? 2 : d) + "%";
const COL = { mine: "#e3ad48", rec: "#32b887", bench: "#9db4c0", ms: "#d17ac2", etf: "#5b6b7a", frontier: "#45a5e8" };

const BENCH_NAME = "S&P 500 (SPY)";
const BENCH_W = A.map(a => a === "SPY" ? 1 : 0);
const HIST_MEAN = D.returns.length
    ? A.map((_, i) => D.returns.reduce((s, row) => s + row[i], 0) / D.returns.length * 252)
    : D.mu.slice();

let MU = D.mu.slice();   // expected returns after the return assumption
let COV = D.cov;         // covariance used by the optimizer
let RF = D.rf;           // risk-free rate
let goal = "maxret";
let w = A.map(() => 1 / N);
let rec = null;
let frontierFree = [], msFree = null;

__SHARED_JS__

// ---------- page state ----------

function mandate() {
    return {
        H: Number($("m-h").value),
        tvol: Number($("m-vol").value) / 100,
        tret: Number($("m-ret").value) / 100,
        maxW: Number($("m-maxw").value) / 100,
        minBnd: Number($("m-bnd").value) / 100
    };
}

function applyAssumptions() {
    const alpha = Number($("p-assume").value);
    const avg = D.mu.reduce((a, b) => a + b, 0) / N;
    MU = D.mu.map(m => alpha * m + (1 - alpha) * avg);
    RF = Number($("m-rf").value) / 100;
    frontierFree = frontierPoints(A.map(() => 0), A.map(() => 1), 40);
    msFree = maxSharpe(A.map(() => 0), A.map(() => 1));
}

function rebuild() {
    const M = mandate();
    const t0 = performance.now();
    rec = solveGoal(M);
    if (rec && !rec.w) rec = null;
    $("m-status").textContent = rec
        ? "Solved exactly in " + Math.max(1, Math.round(performance.now() - t0)) + " ms."
        : "These limits can't add up to 100%. Raise the max per ETF.";
    $("m-load").disabled = !rec;
    render(-1);
}

function updateLabels() {
    $("m-vol-l").textContent = Number($("m-vol").value).toFixed(1) + "%";
    $("m-ret-l").textContent = Number($("m-ret").value).toFixed(1) + "%";
    const h = Number($("m-h").value);
    $("m-h-l").textContent = h + (h === 1 ? " year" : " years");
    $("m-maxw-l").textContent = $("m-maxw").value + "%";
    $("m-bnd-l").textContent = $("m-bnd").value + "%";
    $("m-rf-l").textContent = Number($("m-rf").value).toFixed(2) + "%";
}

function setGoal(g) {
    goal = g;
    document.querySelectorAll("#goal .seg").forEach(b => b.classList.toggle("on", b.dataset.g === g));
    $("fld-vol").style.display = g === "maxret" ? "" : "none";
    $("fld-ret").style.display = g === "minvol" ? "" : "none";
    $("fld-shp").style.display = g === "sharpe" ? "" : "none";
    rebuild();
}

// ---------- rendering ----------

function buildSliders() {
    const box = $("allocation-controls");
    box.innerHTML = "";
    A.forEach((a, i) => {
        const row = document.createElement("div");
        row.className = "allocation-row";
        row.innerHTML =
            `<b>${a}</b>` +
            `<input type="range" min="0" max="100" step="1" value="0" id="slider-${i}">` +
            `<span class="pct" id="label-${i}">0.0%</span>`;
        box.appendChild(row);
        $("slider-" + i).addEventListener("input", e => {
            const v = Number(e.target.value) / 100;
            const others = A.map((_, j) => j).filter(j => j !== i);
            const tot = others.reduce((s, j) => s + w[j], 0);
            others.forEach(j => { w[j] = tot > 0 ? (1 - v) * w[j] / tot : (1 - v) / others.length; });
            w[i] = v;
            render(i);
        });
    });
}

function render(activeIndex) {
    const M = mandate();
    A.forEach((a, i) => {
        $("label-" + i).textContent = pct(w[i], 1);
        if (i !== activeIndex) $("slider-" + i).value = Math.round(w[i] * 100);
    });

    const sMine = stats(w, M.H);
    const sRec = rec ? stats(rec.w, M.H) : null;
    const sBench = stats(BENCH_W, M.H);

    renderComparison(M, [
        { name: "Mine", w: w, s: sMine, c: COL.mine },
        { name: "Recommended", w: rec ? rec.w : null, s: sRec, c: COL.rec },
        { name: "S&P 500", w: BENCH_W, s: sBench, c: COL.bench }
    ]);
    renderRationale(M, sRec, sBench);
    renderWeights();

    const broken = checks(w, sMine, M).filter(x => !x[1] && x[0] !== "Meets the mandate").map(x => x[0].toLowerCase());
    $("constraint-warning").textContent = broken.length ? "! My portfolio misses: " + broken.join("; ") : "";

    drawFrontier(M, sMine, sRec, sBench);
    drawProjection(M);
}

function renderRationale(M, s, b) {
    const box = $("rationale");
    if (!rec || !s) { box.textContent = "No recommendation. The weight limits can't add up to 100%."; return; }
    const holdings = A.map((a, i) => [a, rec.w[i]]).filter(x => x[1] > 0.0005)
        .sort((x, y) => y[1] - x[1]).map(x => x[0] + " " + pct(x[1], 1)).join(", ");
    const shaped = [];
    const capped = A.filter((a, i) => i !== BND && rec.w[i] >= M.maxW - 0.0005);
    if (capped.length && M.maxW < 1) shaped.push("the " + pct(M.maxW, 0) + " cap on " + capped.join(" and "));
    if (M.minBnd > 0 && rec.w[BND] <= M.minBnd + 0.0005) shaped.push("the " + pct(M.minBnd, 0) + " bond floor");

    const intro = "Over a " + M.H + "-year horizon, ";
    let txt;
    if (goal === "maxret") {
        if (!rec.feasible) txt = "No mix gets volatility down to " + pct(M.tvol, 1) + " with these limits. The lowest possible is " + pct(s.vol, 1) + ", shown here. Raise the target or loosen the limits.";
        else if (rec.slack) txt = intro + "even the highest-return mix your limits allow stays under " + pct(M.tvol, 1) + " volatility, so the target is not binding.";
        else { txt = intro + "this is the mix with the highest expected return that keeps volatility at or under " + pct(M.tvol, 1) + "."; shaped.unshift("the volatility target"); }
    } else if (goal === "minvol") {
        if (!rec.feasible) txt = "No mix reaches " + pct(M.tret, 1) + " expected return with these limits. The highest possible is " + pct(s.ret, 1) + ", shown here.";
        else if (rec.slack) txt = intro + "the lowest-risk mix your limits allow already expects " + pct(s.ret, 1) + ", above your " + pct(M.tret, 1) + " target, so no extra risk is needed.";
        else { txt = intro + "this is the lowest-volatility mix that still expects at least " + pct(M.tret, 1) + " a year."; shaped.unshift("the return target"); }
    } else {
        txt = intro + "this is the tangency portfolio: the mix with the best expected return per unit of risk (Sharpe ratio, with a " + pct(RF, 2) + " risk-free rate) inside your limits.";
    }
    txt += " It expects " + pct(s.ret, 1) + " a year at " + pct(s.vol, 1) + " volatility, Sharpe " + s.sharpe.toFixed(2) + ". Holdings: " + holdings + ".";
    if (shaped.length) txt += " What shaped it: " + shaped.join(", ") + ".";
    const sign = x => (x >= 0 ? "+" : "") + x.toFixed(1);
    const dD = (s.mdd - b.mdd) * 100;
    txt += " Versus the S&P 500: " + sign((s.ret - b.ret) * 100) + " pts return, " + sign((s.vol - b.vol) * 100) +
        " pts volatility, and a max drawdown " + Math.abs(dD).toFixed(1) + " pts " + (dD >= 0 ? "smaller" : "deeper") + ".";
    box.textContent = txt;
}

function renderWeights() {
    const bar = (v, c) => `<td style="width:16%"><div class="bar"><div style="width:${v * 100}%;background:${c}"></div></div></td>`;
    let html = "<tr><th>Asset</th><th>Mine</th><th></th><th>Recommended</th><th></th><th>S&amp;P 500</th><th></th></tr>";
    A.forEach((a, i) => {
        const r = rec ? rec.w[i] : 0;
        html += `<tr><td><b>${a}</b></td><td>${pct(w[i], 1)}</td>` + bar(w[i], COL.mine) +
            `<td>${rec ? pct(r, 1) : "--"}</td>` + bar(r, COL.rec) +
            `<td>${pct(BENCH_W[i], 1)}</td>` + bar(BENCH_W[i], COL.bench) + "</tr>";
    });
    $("compare-table").innerHTML = html;
}

// Chart geometry is kept here so the click/drag handlers can read it after each redraw.
let CH = null;

function drawFrontier(M, sMine, sRec, sBench) {
    const msPt = msFree ? { ret: pRet(msFree), vol: pVol(msFree) } : null;
    const assets = A.map((a, i) => ({ asset: a, ret: MU[i], vol: Math.sqrt(D.cov[i][i]) }));
    const xs = frontierFree.map(p => p.vol).concat(assets.map(s => s.vol), [sMine.vol, sBench.vol]);
    const ys = frontierFree.map(p => p.ret).concat(assets.map(s => s.ret), [sMine.ret, sBench.ret]);
    if (sRec) { xs.push(sRec.vol); ys.push(sRec.ret); }
    if (goal === "maxret") xs.push(M.tvol);
    if (goal === "minvol") ys.push(M.tret);

    const xpad = (Math.max(...xs) - Math.min(...xs)) * 0.08;
    const ypad = (Math.max(...ys) - Math.min(...ys)) * 0.10;
    const xmin = Math.max(0, Math.min(...xs) - xpad), xmax = Math.max(...xs) + xpad;
    const ymin = Math.min(...ys) - ypad, ymax = Math.max(...ys) + ypad;

    const W = 720, H = 400, L = 58, R = 20, T = 14, B = 44;
    const x = v => L + (v - xmin) / (xmax - xmin) * (W - L - R);
    const y = v => H - B - (v - ymin) / (ymax - ymin) * (H - T - B);
    const grid = "rgba(128,128,128,0.25)";
    const line = pts => pts.map(p => x(p.vol).toFixed(1) + "," + y(p.ret).toFixed(1)).join(" ");

    let s = `<svg id="fsvg" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Efficient frontier" style="display:block">`;
    for (let i = 0; i <= 5; i++) {
        const yv = ymin + i * (ymax - ymin) / 5, xv = xmin + i * (xmax - xmin) / 5;
        s += `<line x1="${L}" y1="${y(yv)}" x2="${W - R}" y2="${y(yv)}" stroke="${grid}"/>`;
        s += `<line x1="${x(xv)}" y1="${T}" x2="${x(xv)}" y2="${H - B}" stroke="${grid}" stroke-dasharray="2 4"/>`;
        s += `<text x="${L - 8}" y="${y(yv) + 4}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="end">${(yv * 100).toFixed(1)}%</text>`;
        s += `<text x="${x(xv)}" y="${H - B + 16}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="middle">${(xv * 100).toFixed(1)}%</text>`;
    }
    s += `<text x="${(L + W - R) / 2}" y="${H - 6}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="middle">ANNUALIZED VOLATILITY (RISK)</text>`;
    s += `<text x="12" y="${(T + H - B) / 2}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="middle" transform="rotate(-90 12 ${(T + H - B) / 2})">EXPECTED RETURN</text>`;

    // Target line: vertical for a volatility target, horizontal for a return target.
    if (goal === "maxret") {
        const tx = x(M.tvol);
        s += `<line x1="${tx}" y1="${T}" x2="${tx}" y2="${H - B}" stroke="var(--amber)" stroke-width="1.5" stroke-dasharray="5 4"/>`;
        s += `<text x="${tx + 5}" y="${T + 11}" fill="var(--amber)" font-size="10">TARGET VOL ${pct(M.tvol, 1)}</text>`;
    } else if (goal === "minvol") {
        const ty = y(M.tret);
        s += `<line x1="${L}" y1="${ty}" x2="${W - R}" y2="${ty}" stroke="var(--amber)" stroke-width="1.5" stroke-dasharray="5 4"/>`;
        s += `<text x="${W - R - 4}" y="${ty - 5}" fill="var(--amber)" font-size="10" text-anchor="end">TARGET RETURN ${pct(M.tret, 1)}</text>`;
    } else if (msPt && sRec) {
        // Capital market line from the risk-free rate through the recommendation.
        const slope = (sRec.ret - RF) / sRec.vol;
        const x2 = xmax, y2 = RF + slope * x2;
        s += `<clipPath id="plotclip"><rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}"/></clipPath>`;
        s += `<line clip-path="url(#plotclip)" x1="${x(Math.max(0, xmin))}" y1="${y(RF + slope * Math.max(0, xmin))}" x2="${x(x2)}" y2="${y(y2)}" stroke="var(--amber)" stroke-width="1.2" stroke-dasharray="5 4" opacity="0.8"/>`;
        s += `<text x="${L + 6}" y="${T + 11}" fill="var(--amber)" font-size="10">BEST RISK/RETURN LINE (RF ${pct(RF, 2)})</text>`;
    }

    if (frontierFree.length) s += `<polyline points="${line(frontierFree)}" fill="none" stroke="${COL.frontier}" stroke-width="2.5" stroke-linejoin="round"/>`;

    const pts = frontierFree.map(p => ({ px: x(p.vol), py: y(p.ret), label: "Efficient frontier", vol: p.vol, ret: p.ret }));
    const placed = [];
    assets.map((a, i) => i).sort((i, j) => assets[i].vol - assets[j].vol).forEach(i => {
        const a = assets[i], px = x(a.vol), py = y(a.ret);
        let dy = -9;
        for (const cand of [-9, 17, -24, 32]) {
            dy = cand;
            if (!placed.some(p => Math.abs(p.x - px) < 36 && Math.abs(p.y - (py + cand)) < 13)) break;
        }
        placed.push({ x: px, y: py + dy });
        s += `<circle cx="${px}" cy="${py}" r="4" fill="${COL.etf}"/>`;
        s += `<text x="${px}" y="${py + dy}" fill="currentColor" font-size="10" text-anchor="middle">${a.asset}</text>`;
        pts.push({ px: px, py: py, label: a.asset + " (100%)", vol: a.vol, ret: a.ret });
    });

    const dot = (vol, ret, c, r, label) => {
        s += `<circle cx="${x(vol)}" cy="${y(ret)}" r="${r}" fill="${c}" stroke="currentColor" stroke-width="1.5"/>`;
        pts.push({ px: x(vol), py: y(ret), label: label, vol: vol, ret: ret });
    };
    if (msPt) dot(msPt.vol, msPt.ret, COL.ms, 5, "Max Sharpe (no limits)");
    const bx = x(sBench.vol), by = y(sBench.ret);
    s += `<rect x="${bx - 6}" y="${by - 6}" width="12" height="12" fill="${COL.bench}" stroke="currentColor" stroke-width="1.5"/>`;
    pts.push({ px: bx, py: by, label: "S&P 500", vol: sBench.vol, ret: sBench.ret });
    if (sRec) dot(sRec.vol, sRec.ret, COL.rec, 8, "Recommended");
    dot(sMine.vol, sMine.ret, COL.mine, 7, "Mine");

    s += `<line id="chx" x1="0" y1="${T}" x2="0" y2="${H - B}" stroke="#e3ad48" stroke-dasharray="3 3" style="display:none"/>`;
    s += `<line id="chy" x1="${L}" y1="0" x2="${W - R}" y2="0" stroke="#e3ad48" stroke-dasharray="3 3" style="display:none"/>`;
    s += "</svg>";
    $("frontier-chart").innerHTML = s;

    CH = { W: W, H: H, L: L, R: R, T: T, B: B, xmin: xmin, xmax: xmax, ymin: ymin, ymax: ymax, pts: pts };
}

function chartPoint(e) {
    const svg = $("fsvg");
    if (!svg || !CH) return null;
    // Convert screen position to chart units. getScreenCTM handles scaling and centering.
    const pt = svg.createSVGPoint();
    pt.x = e.clientX; pt.y = e.clientY;
    const loc = pt.matrixTransform(svg.getScreenCTM().inverse());
    const mx = loc.x, my = loc.y;
    const inside = mx >= CH.L && mx <= CH.W - CH.R && my >= CH.T && my <= CH.H - CH.B;
    return {
        mx: mx, my: my, inside: inside,
        vol: CH.xmin + (mx - CH.L) / (CH.W - CH.L - CH.R) * (CH.xmax - CH.xmin),
        ret: CH.ymin + (CH.H - CH.B - my) / (CH.H - CH.T - CH.B) * (CH.ymax - CH.ymin)
    };
}

// Clicking the chart sets the target. A Max Sharpe goal switches to the volatility target.
let dragging = false;
function setTargetFromChart(p) {
    if (goal === "minvol") {
        const el = $("m-ret");
        el.value = Math.min(Math.max(Math.round(p.ret * 200) / 2, Number(el.min)), Number(el.max));
    } else {
        const el = $("m-vol");
        el.value = Math.min(Math.max(Math.round(p.vol * 200) / 2, Number(el.min)), Number(el.max));
        if (goal === "sharpe") { goal = "maxret"; setGoal("maxret"); }
    }
    updateLabels();
    rebuild();
}

function wireChart() {
    const wrap = $("frontier-wrap"), tip = $("tip");
    const hide = () => {
        tip.style.display = "none";
        const cx = $("chx"), cy = $("chy");
        if (cx) cx.style.display = "none";
        if (cy) cy.style.display = "none";
    };
    wrap.addEventListener("mousedown", e => {
        const p = chartPoint(e);
        if (p && p.inside) { dragging = true; setTargetFromChart(p); e.preventDefault(); }
    });
    window.addEventListener("mouseup", () => { dragging = false; });
    wrap.addEventListener("mousemove", e => {
        const p = chartPoint(e);
        if (!p || !p.inside) { hide(); return; }
        if (dragging) setTargetFromChart(p);
        const cx = $("chx"), cy = $("chy");
        cx.setAttribute("x1", p.mx); cx.setAttribute("x2", p.mx);
        cy.setAttribute("y1", p.my); cy.setAttribute("y2", p.my);
        cx.style.display = ""; cy.style.display = "";
        let best = null, bd = 18;
        CH.pts.forEach(q => { const d = Math.hypot(q.px - p.mx, q.py - p.my); if (d < bd) { bd = d; best = q; } });
        const wr = wrap.getBoundingClientRect();
        const hint = goal === "minvol" ? "Click: set target return " + pct(p.ret, 1) : "Click: set target vol " + pct(p.vol, 1);
        tip.innerHTML = (best
            ? "<b>" + best.label + "</b><br>Return " + pct(best.ret) + "<br>Risk " + pct(best.vol)
            : "Risk " + pct(p.vol) + "<br>Return " + pct(p.ret)) + '<br><span style="color:var(--amber)">' + hint + "</span>";
        tip.style.display = "block";
        tip.style.left = Math.min(e.clientX - wr.left + 14, wr.width - 190) + "px";
        tip.style.top = (e.clientY - wr.top + 14) + "px";
    });
    wrap.addEventListener("mouseleave", hide);
}

// ---------- wire up ----------

document.querySelectorAll("#goal .seg").forEach(b => b.addEventListener("click", () => setGoal(b.dataset.g)));
["m-vol", "m-ret", "m-maxw", "m-bnd"].forEach(id => $(id).addEventListener("input", () => { updateLabels(); rebuild(); }));
$("m-h").addEventListener("input", () => { updateLabels(); render(-1); });
$("m-rf").addEventListener("input", () => { updateLabels(); applyAssumptions(); rebuild(); });
$("p-assume").addEventListener("change", () => { applyAssumptions(); rebuild(); });
$("m-load").addEventListener("click", () => { if (rec) { w = rec.w.slice(); render(-1); } });
$("reset-button").addEventListener("click", () => { w = A.map(() => 1 / N); render(-1); });
$("builder-status").textContent = "DATA " + D.start + " TO " + D.end + " | EMBEDDED";

buildSliders();
wireChart();
updateLabels();
applyAssumptions();
rebuild();
</script>
"""


# ------------------------------------------
# BLACK-LITTERMAN PORTFOLIO BUILDER
# ------------------------------------------

@app.get("/bl_builder", response_class=HTMLResponse)
def bl_builder(theme: str = "dark"):
    prices, returns = get_portfolio_data("5y")

    payload = {
        "assets": ASSETS,
        "rf": RISK_FREE_RATE,
        "mu": [float(x) for x in returns.mean().values * 252],
        "cov": [[float(x) for x in row] for row in returns.cov().values * 252],
        "returns": np.round(returns[ASSETS].values, 6).tolist(),
        "start": str(prices.index[0].date()),
        "end": str(prices.index[-1].date()),
    }

    data_json = json.dumps(payload).replace("</", "<\\/")

    body = (
        BL_HTML
        .replace("__BUILDER_CSS__", BUILDER_CSS)
        .replace("__SHARED_JS__", SHARED_JS)
        .replace("__DATA__", data_json)
    )

    return make_page(theme, body, "BL", "Black-Litterman Builder")


BL_HTML = r"""
<div class="topbar">
    <h2>Black-Litterman Builder</h2>
    <span class="muted" id="builder-status"></span>
</div>
<p class="muted">
    HOW TO USE: start from the market's implied returns (step 1), add your own views with a confidence level (step 2),
    and see how they blend into new expected returns (step 3). The optimizer then builds a portfolio from those
    blended returns under your mandate (step 4).
</p>

<h3>Step 1: Market prior</h3>
<div class="mandate three">
    <label class="fld"><span>Market portfolio</span>
        <select id="bl-prior">
            <option value="balanced" selected>Balanced market (SPY 25, QQQ 10, VTI 20, BND 35, GLD 10)</option>
            <option value="6040">60/40 (SPY 60, BND 40)</option>
            <option value="equal">Equal weight (20% each)</option>
        </select>
    </label>
    <label class="fld"><span>Risk aversion (delta) <b id="bl-delta-l">2.5</b></span>
        <input id="bl-delta" type="range" min="1" max="5" step="0.1" value="2.5">
    </label>
    <label class="fld"><span>Uncertainty in the prior (tau) <b id="bl-tau-l">0.05</b></span>
        <input id="bl-tau" type="range" min="0.01" max="0.2" step="0.01" value="0.05">
    </label>
</div>
<p class="muted" id="bl-prior-note"></p>

<h3>Step 2: Your views</h3>
<div id="views"></div>
<div class="mandate-actions">
    <button id="add-view" class="ghost">+ Add view</button>
    <span class="muted" id="views-status"></span>
</div>

<h3>Step 3: Expected returns</h3>
<div class="bl-split">
    <table id="ret-table"></table>
    <div class="chart"><div id="ret-chart"></div></div>
</div>
<div class="legend">
    <span><i style="background:#5b6b7a"></i>Historical (last 5 years)</span>
    <span><i style="background:#45a5e8"></i>Market prior</span>
    <span><i style="background:#32b887"></i>Black-Litterman</span>
</div>

<h3>Step 4: Investment mandate</h3>
<div class="goal" id="goal">
    <button data-g="maxret" class="seg">Max return for target volatility</button>
    <button data-g="minvol" class="seg">Min volatility for target return</button>
    <button data-g="sharpe" class="seg on">Max Sharpe ratio</button>
</div>
<div class="mandate">
    <label class="fld" id="fld-vol" style="display:none"><span>Target volatility <b id="m-vol-l">10%</b></span>
        <input id="m-vol" type="range" min="3" max="25" step="0.5" value="10">
    </label>
    <label class="fld" id="fld-ret" style="display:none"><span>Target return <b id="m-ret-l">8%</b></span>
        <input id="m-ret" type="range" min="0" max="20" step="0.5" value="8">
    </label>
    <div class="fld" id="fld-shp"><span>Target</span>
        <span class="muted">None. Picks the best return per unit of risk.</span>
    </div>
    <label class="fld"><span>Investment horizon <b id="m-h-l">5 years</b></span>
        <input id="m-h" type="range" min="1" max="20" step="1" value="5">
    </label>
    <label class="fld"><span>Max allocation per ETF <b id="m-maxw-l">40%</b></span>
        <input id="m-maxw" type="range" min="20" max="100" step="5" value="40">
    </label>
    <label class="fld"><span>Min bond allocation (BND) <b id="m-bnd-l">10%</b></span>
        <input id="m-bnd" type="range" min="0" max="80" step="5" value="10">
    </label>
</div>
<div class="mandate one">
    <label class="fld"><span>Risk-free rate <b id="m-rf-l">4.00%</b></span>
        <input id="m-rf" type="range" min="0" max="8" step="0.25" value="4">
    </label>
</div>
<div class="mandate-actions">
    <button id="m-load" class="ghost">Copy recommendation to my sliders</button>
    <span id="m-status" class="muted"></span>
</div>
<div class="rationale" id="rationale"></div>

<h3>Portfolio comparison</h3>
<table id="cmp-table" class="cmp"></table>
<p class="muted">
    Expected return, volatility and Sharpe use the Black-Litterman returns and covariance. Sortino, max drawdown
    and VaR replay each portfolio's weights over the actual daily history.
</p>

<div class="cols">
    <div class="col">
        <h3>My allocation</h3>
        <div id="allocation-controls"></div>
        <div id="constraint-warning" class="warn"></div>
        <button id="reset-button" class="ghost">Reset to market portfolio</button>
    </div>
    <div class="col">
        <h3>Efficient frontier <span class="muted" style="text-transform:none;letter-spacing:0;font-weight:400">(Black-Litterman returns; click or drag to set the target)</span></h3>
        <div class="chart" id="frontier-wrap" style="position:relative; cursor:crosshair">
            <div id="frontier-chart"></div>
            <div id="tip" class="tip"></div>
        </div>
        <div class="legend">
            <span><i style="background:#45a5e8"></i>Efficient frontier</span>
            <span><i style="background:#e3ad48"></i>Mine</span>
            <span><i style="background:#32b887"></i>Recommended</span>
            <span><i style="background:#d17ac2"></i>Market prior</span>
            <span><i style="background:#9db4c0"></i>S&amp;P 500</span>
            <span><i style="background:#5b6b7a"></i>Single ETFs</span>
        </div>
        <h3>Weights</h3>
        <table id="compare-table"></table>
    </div>
</div>

<h3>Projected growth of $10,000: recommended vs S&amp;P 500</h3>
<div class="proj-head"><div class="proj-stats" id="proj-stats"></div></div>
<div class="chart"><div id="proj-chart"></div></div>
<div class="legend">
    <span><i style="background:#32b887"></i>Recommended (median)</span>
    <span><i style="background:#9db4c0"></i>S&amp;P 500 (median)</span>
    <span><i style="background:rgba(128,128,128,.35)"></i>Shaded: 90% of likely outcomes</span>
</div>
<p class="muted" id="proj-note"></p>

<h3>Black-Litterman methodology</h3>
<div class="method">
    <p><b>Prior:</b> reverse optimization. If the market portfolio is the best portfolio, its implied excess
    returns are delta times the covariance times the market weights. These are the returns you would expect with no
    opinions of your own.</p>
    <p><b>Views:</b> each view is either absolute ("GLD returns 5%") or relative ("QQQ beats SPY by 2%").
    Confidence sets how far the view pulls the returns, using Idzorek's method: 100% moves them all the way to the
    view, 0% ignores it.</p>
    <p><b>Posterior:</b> the prior and views are blended by how certain each one is (Bayes' rule). The covariance
    also grows slightly to reflect uncertainty about the returns.</p>
    <p><b>Optimizer:</b> the same exact Markowitz solver as the Portfolio Builder, fed with the blended returns.
    With no views and no binding limits, the Max Sharpe portfolio is the market portfolio itself.</p>
</div>
<p class="muted">
    Black-Litterman does not make returns "correct". It makes them more stable and easier to defend, because they
    start from the market and only move where you have a stated, measured opinion. Results are still estimates.
</p>

__BUILDER_CSS__
<style>
    .mandate.three {grid-template-columns:2fr 1fr 1fr}
    .mandate.one {grid-template-columns:minmax(0,1fr); margin-top:10px; max-width:50%}
    .view {display:grid; grid-template-columns:120px 80px 96px 80px 120px minmax(160px,1fr) 34px; gap:8px; align-items:center;
        background:var(--card); border:1px solid var(--bd); border-left:3px solid #32b887; padding:8px 10px; margin-bottom:6px}
    .view select, .view input[type=number] {background:var(--bg); color:var(--text); border:1px solid var(--bd); padding:5px 6px; font-family:inherit; font-size:12px; width:100%}
    .view .word {color:var(--mut); font-size:11px; text-align:center}
    .view .conf {display:flex; align-items:center; gap:8px}
    .view .conf input {flex:1}
    .view .conf b {color:var(--amber); min-width:40px; text-align:right}
    .view .del {margin:0; padding:5px 0; width:30px}
    .view .say {grid-column:1 / -1; font-size:11px; color:var(--mut)}
    .bl-split {display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:16px; align-items:start}
    .shift-up {color:var(--up)} .shift-dn {color:var(--down)}
    @media(max-width:900px) {
        .bl-split {grid-template-columns:1fr}
        .mandate.three {grid-template-columns:1fr}
        .mandate.one {max-width:100%}
        .view {grid-template-columns:1fr 1fr}
    }
</style>

<script>
const D = __DATA__;
const A = D.assets;
const N = A.length;
const BND = A.indexOf("BND");
const $ = id => document.getElementById(id);
const pct = (v, d) => (v * 100).toFixed(d === undefined ? 2 : d) + "%";
const COL = { mine: "#e3ad48", rec: "#32b887", bench: "#9db4c0", mkt: "#d17ac2", etf: "#5b6b7a", frontier: "#45a5e8", hist: "#5b6b7a" };

const vec = o => A.map(a => o[a] || 0);
const PRIORS = {
    balanced: vec({ SPY: 0.25, QQQ: 0.10, VTI: 0.20, BND: 0.35, GLD: 0.10 }),
    "6040": vec({ SPY: 0.60, BND: 0.40 }),
    equal: A.map(() => 1 / N)
};
const BENCH_W = A.map(a => a === "SPY" ? 1 : 0);

let MU = D.mu.slice();   // Black-Litterman expected returns (total, not excess)
let COV = D.cov;         // Black-Litterman covariance
let PI = D.mu.slice();   // market prior returns (total)
let RF = D.rf;
let W_MKT = PRIORS.balanced;
let goal = "sharpe";
let w = W_MKT.slice();
let rec = null;
let frontier = [];
let blError = "";

let views = [
    { type: "abs", a: "GLD", b: "SPY", q: 6, conf: 60 },
    { type: "rel", a: "QQQ", b: "SPY", q: 2, conf: 40 }
];

__SHARED_JS__

// ---------- matrix helpers ----------
const matMul = (X, Y) => X.map(r => Y[0].map((_, j) => r.reduce((s, v, k) => s + v * Y[k][j], 0)));
const transpose = X => X[0].map((_, j) => X.map(r => r[j]));
function invert(M) {
    const n = M.length;
    const a = M.map((r, i) => r.concat(Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))));
    for (let c = 0; c < n; c++) {
        let p = c;
        for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
        if (Math.abs(a[p][c]) < 1e-14) return null;
        [a[c], a[p]] = [a[p], a[c]];
        const piv = a[c][c];
        for (let k = 0; k < 2 * n; k++) a[c][k] /= piv;
        for (let r = 0; r < n; r++) {
            if (r === c) continue;
            const f = a[r][c];
            if (f === 0) continue;
            for (let k = 0; k < 2 * n; k++) a[r][k] -= f * a[c][k];
        }
    }
    return a.map(r => r.slice(n));
}

// ---------- Black-Litterman ----------
// Prior:      Pi = delta * Sigma * w_mkt                (implied excess returns)
// Views:      P * mu = Q, with uncertainty Omega
// Idzorek:    omega_k = ((1 - c) / c) * tau * p_k Sigma p_k'
// Posterior:  mu = Pi + tau Sigma P' (P tau Sigma P' + Omega)^-1 (Q - P Pi)
//             Sigma_BL = Sigma + tau Sigma - tau Sigma P' (P tau Sigma P' + Omega)^-1 P tau Sigma
function computeBL() {
    const S = D.cov;
    const delta = Number($("bl-delta").value);
    const tau = Number($("bl-tau").value);
    RF = Number($("m-rf").value) / 100;
    W_MKT = PRIORS[$("bl-prior").value];

    const piEx = S.map(row => delta * row.reduce((s, v, j) => s + v * W_MKT[j], 0));
    PI = piEx.map(x => x + RF);

    const tS = S.map(r => r.map(v => v * tau));
    const active = views.filter(v => v.conf > 0 && (v.type === "abs" || v.a !== v.b));
    blError = "";

    if (!active.length) {
        MU = PI.slice();
        COV = S.map((r, i) => r.map((v, j) => v + tS[i][j]));
        return;
    }

    const P = active.map(v => A.map(a => v.type === "abs" ? (a === v.a ? 1 : 0) : (a === v.a ? 1 : a === v.b ? -1 : 0)));
    const Q = active.map(v => v.type === "abs" ? v.q / 100 - RF : v.q / 100);
    const PtS = matMul(P, tS);                    // K x N
    const PtSPt = matMul(PtS, transpose(P));      // K x K
    const Mx = PtSPt.map((r, i) => r.map((v, j) => {
        if (i !== j) return v;
        const c = Math.min(active[i].conf / 100, 1);
        return v + (c >= 1 ? 0 : (1 - c) / c * PtSPt[i][i]);
    }));
    const inv = invert(Mx);
    if (!inv) {
        blError = "Two of your views say the same thing at 100% confidence. Lower one confidence or remove a view.";
        MU = PI.slice();
        COV = S.map((r, i) => r.map((v, j) => v + tS[i][j]));
        return;
    }
    const resid = Q.map((q, k) => q - P[k].reduce((s, p, i) => s + p * piEx[i], 0));
    const z = inv.map(r => r.reduce((s, v, k) => s + v * resid[k], 0));
    const muEx = piEx.map((p, i) => p + PtS.reduce((s, row, k) => s + row[i] * z[k], 0));
    const shrink = matMul(transpose(PtS), matMul(inv, PtS));
    COV = S.map((r, i) => r.map((v, j) => v + tS[i][j] - shrink[i][j]));
    MU = muEx.map(x => x + RF);
}

// ---------- views UI ----------
function assetOptions(sel) { return A.map(a => `<option${a === sel ? " selected" : ""}>${a}</option>`).join(""); }

function viewSentence(v) {
    if (v.conf === 0) return "Ignored (0% confidence).";
    if (v.type === "rel" && v.a === v.b) return "Pick two different ETFs.";
    return v.type === "abs"
        ? `I am ${v.conf}% confident ${v.a} will return ${Number(v.q).toFixed(1)}% a year.`
        : `I am ${v.conf}% confident ${v.a} will beat ${v.b} by ${Number(v.q).toFixed(1)} pts a year.`;
}

function renderViews() {
    const box = $("views");
    if (!views.length) {
        box.innerHTML = '<div class="muted" style="padding:8px 0">No views. Returns stay at the market prior. Add a view to tilt the portfolio.</div>';
    } else {
        box.innerHTML = views.map((v, i) => `
            <div class="view" data-i="${i}">
                <select data-k="type"><option value="abs"${v.type === "abs" ? " selected" : ""}>Absolute</option><option value="rel"${v.type === "rel" ? " selected" : ""}>Relative</option></select>
                <select data-k="a">${assetOptions(v.a)}</select>
                <span class="word">${v.type === "abs" ? "will return" : "will beat"}</span>
                ${v.type === "rel" ? `<select data-k="b">${assetOptions(v.b)}</select>` : '<span></span>'}
                <span class="word" style="display:flex;align-items:center;gap:6px">${v.type === "rel" ? "by" : ""}<input data-k="q" type="number" step="0.5" value="${v.q}"> %</span>
                <span class="conf"><span class="word">Confidence</span><input data-k="conf" type="range" min="0" max="100" step="5" value="${v.conf}"><b>${v.conf}%</b></span>
                <button class="ghost del" data-k="del" title="Remove view">&times;</button>
                <div class="say">${viewSentence(v)}</div>
            </div>`).join("");
    }
    $("add-view").disabled = views.length >= 5;
    $("views-status").textContent = views.length >= 5 ? "Up to 5 views." : "";
}

function onViewInput(e) {
    const row = e.target.closest(".view");
    if (!row) return;
    const i = Number(row.dataset.i), k = e.target.dataset.k, v = views[i];
    if (k === "del") { views.splice(i, 1); renderViews(); refresh(); return; }
    if (k === "type") {
        v.type = e.target.value;
        if (v.type === "rel" && v.b === v.a) v.b = A.find(a => a !== v.a);
        v.q = v.type === "abs" ? 6 : 2;
        renderViews(); refresh(); return;
    }
    if (k === "a" || k === "b") v[k] = e.target.value;
    if (k === "q") v.q = Number(e.target.value) || 0;
    if (k === "conf") { v.conf = Number(e.target.value); row.querySelector(".conf b").textContent = v.conf + "%"; }
    row.querySelector(".say").textContent = viewSentence(v);
    refresh();
}

// ---------- returns table and bar chart ----------
function renderReturns() {
    let html = "<tr><th>Asset</th><th>Historical</th><th>Market prior</th><th>Black-Litterman</th><th>Shift vs prior</th></tr>";
    A.forEach((a, i) => {
        const d = MU[i] - PI[i];
        const cls = Math.abs(d) < 0.0005 ? "" : d > 0 ? "shift-up" : "shift-dn";
        html += `<tr><td><b>${a}</b></td><td>${pct(D.mu[i], 1)}</td><td>${pct(PI[i], 1)}</td>` +
            `<td><b style="color:#32b887">${pct(MU[i], 1)}</b></td><td class="${cls}">${d >= 0 ? "+" : ""}${(d * 100).toFixed(2)} pts</td></tr>`;
    });
    $("ret-table").innerHTML = html;

    const vals = A.flatMap((_, i) => [D.mu[i], PI[i], MU[i]]).concat([0]);
    const vmin = Math.min(...vals), vmax = Math.max(...vals);
    const pad = (vmax - vmin) * 0.1 || 0.01;
    const lo = vmin - (vmin < 0 ? pad : 0), hi = vmax + pad;
    const W = 520, H = 250, L = 46, R = 10, T = 12, B = 28;
    const y = v => H - B - (v - lo) / (hi - lo) * (H - T - B);
    const gw = (W - L - R) / N, bw = gw / 4.2;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Expected returns by ETF" style="display:block">`;
    for (let k = 0; k <= 4; k++) {
        const v = lo + k * (hi - lo) / 4;
        s += `<line x1="${L}" y1="${y(v)}" x2="${W - R}" y2="${y(v)}" stroke="rgba(128,128,128,0.22)"/>`;
        s += `<text x="${L - 6}" y="${y(v) + 4}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="end">${(v * 100).toFixed(0)}%</text>`;
    }
    s += `<line x1="${L}" y1="${y(0)}" x2="${W - R}" y2="${y(0)}" stroke="currentColor" opacity="0.5"/>`;
    A.forEach((a, i) => {
        const x0 = L + i * gw + (gw - 3 * bw) / 2;
        [[D.mu[i], COL.hist], [PI[i], COL.frontier], [MU[i], COL.rec]].forEach(([v, c], k) => {
            const top = Math.min(y(v), y(0)), h = Math.max(Math.abs(y(v) - y(0)), 1);
            s += `<rect x="${x0 + k * bw}" y="${top}" width="${bw - 2}" height="${h}" fill="${c}"><title>${a}: ${pct(v, 1)}</title></rect>`;
        });
        s += `<text x="${L + i * gw + gw / 2}" y="${H - 8}" fill="currentColor" font-size="11" text-anchor="middle">${a}</text>`;
    });
    $("ret-chart").innerHTML = s + "</svg>";

    const mktRet = W_MKT.reduce((s, v, i) => s + v * PI[i], 0);
    $("bl-prior-note").textContent =
        "With these settings the market portfolio is expected to earn " + pct(mktRet, 1) + " a year (" +
        pct(mktRet - RF, 1) + " above cash). Higher delta means investors demand more return for risk, " +
        "which raises every implied return. Higher tau lets your views move the returns more.";
}

// ---------- mandate, solve, render ----------
function mandate() {
    return {
        H: Number($("m-h").value),
        tvol: Number($("m-vol").value) / 100,
        tret: Number($("m-ret").value) / 100,
        maxW: Number($("m-maxw").value) / 100,
        minBnd: Number($("m-bnd").value) / 100
    };
}

function updateLabels() {
    $("bl-delta-l").textContent = Number($("bl-delta").value).toFixed(1);
    $("bl-tau-l").textContent = Number($("bl-tau").value).toFixed(2);
    $("m-vol-l").textContent = Number($("m-vol").value).toFixed(1) + "%";
    $("m-ret-l").textContent = Number($("m-ret").value).toFixed(1) + "%";
    const h = Number($("m-h").value);
    $("m-h-l").textContent = h + (h === 1 ? " year" : " years");
    $("m-maxw-l").textContent = $("m-maxw").value + "%";
    $("m-bnd-l").textContent = $("m-bnd").value + "%";
    $("m-rf-l").textContent = Number($("m-rf").value).toFixed(2) + "%";
}

function setGoal(g) {
    goal = g;
    document.querySelectorAll("#goal .seg").forEach(b => b.classList.toggle("on", b.dataset.g === g));
    $("fld-vol").style.display = g === "maxret" ? "" : "none";
    $("fld-ret").style.display = g === "minvol" ? "" : "none";
    $("fld-shp").style.display = g === "sharpe" ? "" : "none";
    solve();
}

// Recompute Black-Litterman returns, then re-solve.
function refresh() {
    computeBL();
    frontier = frontierPoints(A.map(() => 0), A.map(() => 1), 40);
    renderReturns();
    solve();
}

function solve() {
    const t0 = performance.now();
    rec = solveGoal(mandate());
    if (rec && !rec.w) rec = null;
    $("m-status").textContent = blError || (rec
        ? "Solved exactly in " + Math.max(1, Math.round(performance.now() - t0)) + " ms."
        : "These limits can't add up to 100%. Raise the max per ETF.");
    $("m-load").disabled = !rec;
    render(-1);
}

function buildSliders() {
    const box = $("allocation-controls");
    box.innerHTML = "";
    A.forEach((a, i) => {
        const row = document.createElement("div");
        row.className = "allocation-row";
        row.innerHTML = `<b>${a}</b><input type="range" min="0" max="100" step="1" value="0" id="slider-${i}"><span class="pct" id="label-${i}">0.0%</span>`;
        box.appendChild(row);
        $("slider-" + i).addEventListener("input", e => {
            const v = Number(e.target.value) / 100;
            const others = A.map((_, j) => j).filter(j => j !== i);
            const tot = others.reduce((s, j) => s + w[j], 0);
            others.forEach(j => { w[j] = tot > 0 ? (1 - v) * w[j] / tot : (1 - v) / others.length; });
            w[i] = v;
            render(i);
        });
    });
}

function render(activeIndex) {
    const M = mandate();
    A.forEach((a, i) => {
        $("label-" + i).textContent = pct(w[i], 1);
        if (i !== activeIndex) $("slider-" + i).value = Math.round(w[i] * 100);
    });
    const sMine = stats(w, M.H);
    const sRec = rec ? stats(rec.w, M.H) : null;
    const sMkt = stats(W_MKT, M.H);
    const sBench = stats(BENCH_W, M.H);

    renderComparison(M, [
        { name: "Mine", w: w, s: sMine, c: COL.mine },
        { name: "BL recommended", w: rec ? rec.w : null, s: sRec, c: COL.rec },
        { name: "Market prior", w: W_MKT, s: sMkt, c: COL.mkt },
        { name: "S&P 500", w: BENCH_W, s: sBench, c: COL.bench }
    ]);
    renderRationale(M, sRec, sBench);
    renderWeights();

    const broken = checks(w, sMine, M).filter(x => !x[1] && x[0] !== "Meets the mandate").map(x => x[0].toLowerCase());
    $("constraint-warning").textContent = broken.length ? "! My portfolio misses: " + broken.join("; ") : "";

    drawFrontier(M, sMine, sRec, sMkt, sBench);
    drawProjection(M);
}

function renderRationale(M, s, b) {
    const box = $("rationale");
    if (!rec || !s) { box.textContent = "No recommendation. The weight limits can't add up to 100%."; return; }
    const active = views.filter(v => v.conf > 0 && (v.type === "abs" || v.a !== v.b));
    const tilts = A.map((a, i) => [a, rec.w[i] - W_MKT[i]]).filter(x => Math.abs(x[1]) >= 0.01).sort((x, y) => y[1] - x[1]);
    const more = tilts.filter(x => x[1] > 0).map(x => x[0] + " (+" + (x[1] * 100).toFixed(1) + " pts)");
    const less = tilts.filter(x => x[1] < 0).map(x => x[0] + " (" + (x[1] * 100).toFixed(1) + " pts)");

    let txt = active.length
        ? "Returns start from the market prior and are blended with your " + active.length + (active.length === 1 ? " view. " : " views. ")
        : "With no views, returns are the market prior, so the optimizer stays close to the market portfolio. ";
    if (goal === "maxret") txt += rec.feasible ? "This is the highest-return mix with volatility at or under " + pct(M.tvol, 1) + ". " : "No mix reaches " + pct(M.tvol, 1) + " volatility under these limits; this is the lowest-risk one. ";
    else if (goal === "minvol") txt += rec.feasible ? "This is the lowest-risk mix expecting at least " + pct(M.tret, 1) + ". " : "No mix reaches " + pct(M.tret, 1) + " under these limits; this is the highest-return one. ";
    else txt += "This is the mix with the best return per unit of risk inside your limits. ";
    txt += "It expects " + pct(s.ret, 1) + " a year at " + pct(s.vol, 1) + " volatility, Sharpe " + s.sharpe.toFixed(2) + ". ";
    if (more.length || less.length) {
        txt += "Versus the market portfolio it holds " + (more.length ? "more " + more.join(", ") : "") +
            (more.length && less.length ? " and " : "") + (less.length ? "less " + less.join(", ") : "") + ". ";
    } else txt += "It matches the market portfolio within 1 pt on every ETF. ";
    const capped = A.filter((a, i) => i !== BND && rec.w[i] >= M.maxW - 0.0005);
    if (capped.length && M.maxW < 1) txt += "The " + pct(M.maxW, 0) + " cap holds back " + capped.join(" and ") + ". ";
    const sign = x => (x >= 0 ? "+" : "") + x.toFixed(1);
    txt += "Versus the S&P 500: " + sign((s.ret - b.ret) * 100) + " pts return, " + sign((s.vol - b.vol) * 100) + " pts volatility.";
    box.textContent = txt;
}

function renderWeights() {
    const bar = (v, c) => `<td style="width:13%"><div class="bar"><div style="width:${v * 100}%;background:${c}"></div></div></td>`;
    let html = "<tr><th>Asset</th><th>Mine</th><th></th><th>BL recommended</th><th></th><th>Market prior</th><th></th></tr>";
    A.forEach((a, i) => {
        const r = rec ? rec.w[i] : 0;
        html += `<tr><td><b>${a}</b></td><td>${pct(w[i], 1)}</td>` + bar(w[i], COL.mine) +
            `<td>${rec ? pct(r, 1) : "--"}</td>` + bar(r, COL.rec) +
            `<td>${pct(W_MKT[i], 1)}</td>` + bar(W_MKT[i], COL.mkt) + "</tr>";
    });
    $("compare-table").innerHTML = html;
}

let CH = null;
function drawFrontier(M, sMine, sRec, sMkt, sBench) {
    const assets = A.map((a, i) => ({ asset: a, ret: MU[i], vol: Math.sqrt(COV[i][i]) }));
    const xs = frontier.map(p => p.vol).concat(assets.map(s => s.vol), [sMine.vol, sMkt.vol, sBench.vol]);
    const ys = frontier.map(p => p.ret).concat(assets.map(s => s.ret), [sMine.ret, sMkt.ret, sBench.ret]);
    if (sRec) { xs.push(sRec.vol); ys.push(sRec.ret); }
    if (goal === "maxret") xs.push(M.tvol);
    if (goal === "minvol") ys.push(M.tret);
    const xpad = (Math.max(...xs) - Math.min(...xs)) * 0.08, ypad = (Math.max(...ys) - Math.min(...ys)) * 0.12;
    const xmin = Math.max(0, Math.min(...xs) - xpad), xmax = Math.max(...xs) + xpad;
    const ymin = Math.min(...ys) - ypad, ymax = Math.max(...ys) + ypad;
    const W = 720, H = 400, L = 58, R = 20, T = 14, B = 44;
    const x = v => L + (v - xmin) / (xmax - xmin) * (W - L - R);
    const y = v => H - B - (v - ymin) / (ymax - ymin) * (H - T - B);
    const grid = "rgba(128,128,128,0.25)";

    let s = `<svg id="fsvg" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Efficient frontier" style="display:block">`;
    s += `<clipPath id="plotclip"><rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}"/></clipPath>`;
    for (let i = 0; i <= 5; i++) {
        const yv = ymin + i * (ymax - ymin) / 5, xv = xmin + i * (xmax - xmin) / 5;
        s += `<line x1="${L}" y1="${y(yv)}" x2="${W - R}" y2="${y(yv)}" stroke="${grid}"/>`;
        s += `<line x1="${x(xv)}" y1="${T}" x2="${x(xv)}" y2="${H - B}" stroke="${grid}" stroke-dasharray="2 4"/>`;
        s += `<text x="${L - 8}" y="${y(yv) + 4}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="end">${(yv * 100).toFixed(1)}%</text>`;
        s += `<text x="${x(xv)}" y="${H - B + 16}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="middle">${(xv * 100).toFixed(1)}%</text>`;
    }
    s += `<text x="${(L + W - R) / 2}" y="${H - 6}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="middle">VOLATILITY (RISK)</text>`;
    s += `<text x="12" y="${(T + H - B) / 2}" fill="currentColor" opacity="0.7" font-size="10" text-anchor="middle" transform="rotate(-90 12 ${(T + H - B) / 2})">BLACK-LITTERMAN RETURN</text>`;

    if (goal === "maxret") {
        const tx = x(M.tvol);
        s += `<line x1="${tx}" y1="${T}" x2="${tx}" y2="${H - B}" stroke="var(--amber)" stroke-width="1.5" stroke-dasharray="5 4"/>`;
        s += `<text x="${tx + 5}" y="${T + 11}" fill="var(--amber)" font-size="10">TARGET VOL ${pct(M.tvol, 1)}</text>`;
    } else if (goal === "minvol") {
        const ty = y(M.tret);
        s += `<line x1="${L}" y1="${ty}" x2="${W - R}" y2="${ty}" stroke="var(--amber)" stroke-width="1.5" stroke-dasharray="5 4"/>`;
        s += `<text x="${W - R - 4}" y="${ty - 5}" fill="var(--amber)" font-size="10" text-anchor="end">TARGET RETURN ${pct(M.tret, 1)}</text>`;
    } else if (sRec && sRec.vol > 0) {
        const slope = (sRec.ret - RF) / sRec.vol, x0 = Math.max(0, xmin);
        s += `<line clip-path="url(#plotclip)" x1="${x(x0)}" y1="${y(RF + slope * x0)}" x2="${x(xmax)}" y2="${y(RF + slope * xmax)}" stroke="var(--amber)" stroke-width="1.2" stroke-dasharray="5 4" opacity="0.8"/>`;
        s += `<text x="${L + 6}" y="${T + 11}" fill="var(--amber)" font-size="10">BEST RISK/RETURN LINE (RF ${pct(RF, 2)})</text>`;
    }
    if (frontier.length) s += `<polyline points="${frontier.map(p => x(p.vol).toFixed(1) + "," + y(p.ret).toFixed(1)).join(" ")}" fill="none" stroke="${COL.frontier}" stroke-width="2.5" stroke-linejoin="round"/>`;

    const pts = frontier.map(p => ({ px: x(p.vol), py: y(p.ret), label: "Efficient frontier", vol: p.vol, ret: p.ret }));
    const placed = [];
    assets.map((a, i) => i).sort((i, j) => assets[i].vol - assets[j].vol).forEach(i => {
        const a = assets[i], px = x(a.vol), py = y(a.ret);
        let dy = -9;
        for (const cand of [-9, 17, -24, 32]) {
            dy = cand;
            if (!placed.some(p => Math.abs(p.x - px) < 36 && Math.abs(p.y - (py + cand)) < 13)) break;
        }
        placed.push({ x: px, y: py + dy });
        s += `<circle cx="${px}" cy="${py}" r="4" fill="${COL.etf}"/><text x="${px}" y="${py + dy}" fill="currentColor" font-size="10" text-anchor="middle">${a.asset}</text>`;
        pts.push({ px: px, py: py, label: a.asset + " (100%)", vol: a.vol, ret: a.ret });
    });
    const dot = (st, c, r, label) => {
        s += `<circle cx="${x(st.vol)}" cy="${y(st.ret)}" r="${r}" fill="${c}" stroke="currentColor" stroke-width="1.5"/>`;
        pts.push({ px: x(st.vol), py: y(st.ret), label: label, vol: st.vol, ret: st.ret });
    };
    const bx = x(sBench.vol), by = y(sBench.ret);
    s += `<rect x="${bx - 6}" y="${by - 6}" width="12" height="12" fill="${COL.bench}" stroke="currentColor" stroke-width="1.5"/>`;
    pts.push({ px: bx, py: by, label: "S&P 500", vol: sBench.vol, ret: sBench.ret });
    dot(sMkt, COL.mkt, 6, "Market prior");
    if (sRec) dot(sRec, COL.rec, 8, "BL recommended");
    dot(sMine, COL.mine, 7, "Mine");
    s += `<line id="chx" x1="0" y1="${T}" x2="0" y2="${H - B}" stroke="#e3ad48" stroke-dasharray="3 3" style="display:none"/>`;
    s += `<line id="chy" x1="${L}" y1="0" x2="${W - R}" y2="0" stroke="#e3ad48" stroke-dasharray="3 3" style="display:none"/>`;
    $("frontier-chart").innerHTML = s + "</svg>";
    CH = { W: W, H: H, L: L, R: R, T: T, B: B, xmin: xmin, xmax: xmax, ymin: ymin, ymax: ymax, pts: pts };
}

function chartPoint(e) {
    const svg = $("fsvg");
    if (!svg || !CH) return null;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX; pt.y = e.clientY;
    const loc = pt.matrixTransform(svg.getScreenCTM().inverse());
    return {
        mx: loc.x, my: loc.y,
        inside: loc.x >= CH.L && loc.x <= CH.W - CH.R && loc.y >= CH.T && loc.y <= CH.H - CH.B,
        vol: CH.xmin + (loc.x - CH.L) / (CH.W - CH.L - CH.R) * (CH.xmax - CH.xmin),
        ret: CH.ymin + (CH.H - CH.B - loc.y) / (CH.H - CH.T - CH.B) * (CH.ymax - CH.ymin)
    };
}

let dragging = false;
function setTargetFromChart(p) {
    if (goal === "minvol") {
        const el = $("m-ret");
        el.value = Math.min(Math.max(Math.round(p.ret * 200) / 2, Number(el.min)), Number(el.max));
        updateLabels(); solve();
    } else {
        const el = $("m-vol");
        el.value = Math.min(Math.max(Math.round(p.vol * 200) / 2, Number(el.min)), Number(el.max));
        updateLabels();
        if (goal === "sharpe") setGoal("maxret"); else solve();
    }
}

function wireChart() {
    const wrap = $("frontier-wrap"), tip = $("tip");
    const hide = () => {
        tip.style.display = "none";
        if ($("chx")) $("chx").style.display = "none";
        if ($("chy")) $("chy").style.display = "none";
    };
    wrap.addEventListener("mousedown", e => {
        const p = chartPoint(e);
        if (p && p.inside) { dragging = true; setTargetFromChart(p); e.preventDefault(); }
    });
    window.addEventListener("mouseup", () => { dragging = false; });
    wrap.addEventListener("mousemove", e => {
        const p = chartPoint(e);
        if (!p || !p.inside) { hide(); return; }
        if (dragging) setTargetFromChart(p);
        const cx = $("chx"), cy = $("chy");
        cx.setAttribute("x1", p.mx); cx.setAttribute("x2", p.mx);
        cy.setAttribute("y1", p.my); cy.setAttribute("y2", p.my);
        cx.style.display = ""; cy.style.display = "";
        let best = null, bd = 18;
        CH.pts.forEach(q => { const d = Math.hypot(q.px - p.mx, q.py - p.my); if (d < bd) { bd = d; best = q; } });
        const wr = wrap.getBoundingClientRect();
        const hint = goal === "minvol" ? "Click: set target return " + pct(p.ret, 1) : "Click: set target vol " + pct(p.vol, 1);
        tip.innerHTML = (best ? "<b>" + best.label + "</b><br>Return " + pct(best.ret) + "<br>Risk " + pct(best.vol)
            : "Risk " + pct(p.vol) + "<br>Return " + pct(p.ret)) + '<br><span style="color:var(--amber)">' + hint + "</span>";
        tip.style.display = "block";
        tip.style.left = Math.min(e.clientX - wr.left + 14, wr.width - 190) + "px";
        tip.style.top = (e.clientY - wr.top + 14) + "px";
    });
    wrap.addEventListener("mouseleave", hide);
}

// ---------- wire up ----------
$("views").addEventListener("input", onViewInput);
$("views").addEventListener("change", e => { if (e.target.tagName === "SELECT") onViewInput(e); });
$("views").addEventListener("click", e => { if (e.target.dataset.k === "del") onViewInput(e); });
$("add-view").addEventListener("click", () => {
    if (views.length >= 5) return;
    views.push({ type: "abs", a: "SPY", b: "BND", q: 7, conf: 50 });
    renderViews(); refresh();
});
["bl-delta", "bl-tau", "m-rf"].forEach(id => $(id).addEventListener("input", () => { updateLabels(); refresh(); }));
$("bl-prior").addEventListener("change", () => { refresh(); });
document.querySelectorAll("#goal .seg").forEach(b => b.addEventListener("click", () => setGoal(b.dataset.g)));
["m-vol", "m-ret", "m-maxw", "m-bnd"].forEach(id => $(id).addEventListener("input", () => { updateLabels(); solve(); }));
$("m-h").addEventListener("input", () => { updateLabels(); render(-1); });
$("m-load").addEventListener("click", () => { if (rec) { w = rec.w.slice(); render(-1); } });
$("reset-button").addEventListener("click", () => { w = W_MKT.slice(); render(-1); });
$("builder-status").textContent = "DATA " + D.start + " TO " + D.end + " | EMBEDDED";

buildSliders();
wireChart();
updateLabels();
renderViews();
refresh();
</script>
"""


# ------------------------------------------
# RETAIL ALT-DATA TRACKER (FINOS Perspective)
# ------------------------------------------
# Serves the separate retail-alt-data-tracker project as a widget. The page and
# its Arrow feed are read from disk on every request, so rerunning that project's
# pipeline and refreshing the widget shows the new data. The feed is embedded in
# the page so the widget frame does not need to fetch anything from this server.

TRACKER_DIR = Path(os.environ.get("TRACKER_DIR", str(Path.home() / "retail-alt-data-tracker")))


@app.get("/retail_alt_data", response_class=HTMLResponse)
def retail_alt_data(theme: str = "dark"):
    index = TRACKER_DIR / "index.html"
    feed = TRACKER_DIR / "data" / "dashboard_feed.arrow"
    status = TRACKER_DIR / "data" / "collector_status.json"

    if not index.exists() or not feed.exists():
        body = f"""
        <h2>Retail Alt-Data Tracker</h2>
        <p>Could not find the tracker files in <code>{TRACKER_DIR}</code>.</p>
        <p class="muted">Run the tracker pipeline first (python src/build_arrow_feed.py), or set the
        TRACKER_DIR environment variable to that folder before starting uvicorn.</p>
        """
        return make_page(theme, body, "ALTD", "Retail Alt-Data")

    feed_b64 = base64.b64encode(feed.read_bytes()).decode("ascii")
    status_json = status.read_text().replace("</", "<\\/") if status.exists() else "null"
    inject = (
        "<script>"
        f'window.__EMBEDDED_FEED_B64="{feed_b64}";'
        f"window.__EMBEDDED_STATUS={status_json};"
        "</script>\n"
    )
    html = index.read_text().replace('<script type="module">', inject + '<script type="module">', 1)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


# ------------------------------------------
# RISK ANALYTICS
# ------------------------------------------

RISK_WINDOW = 63          # rolling volatility window (about 3 months)
RISK_NOTIONAL = 1_000_000  # dollar figure used to show VaR in dollars

_risk_cache = {}


def drawdown_episodes(wealth, dates, top=5):
    """Find the worst peak-to-trough drops and how long each took to recover."""
    peak = np.maximum.accumulate(wealth)
    dd = wealth / peak - 1

    episodes = []
    i, n = 0, len(dd)

    while i < n:
        if dd[i] < 0:
            start = i - 1 if i > 0 else 0
            j = i
            while j < n and dd[j] < 0:
                j += 1
            trough = start + int(np.argmin(dd[start:j]))
            recovered = j < n

            episodes.append({
                "peak": str(dates[start].date()),
                "trough": str(dates[trough].date()),
                "recovery": str(dates[j].date()) if recovered else "Ongoing",
                "depth": float(dd[trough]),
                "days_to_trough": trough - start,
                "days_total": (j if recovered else n - 1) - start,
            })
            i = j
        else:
            i += 1

    episodes.sort(key=lambda e: e["depth"])
    return episodes[:top]


def risk_metrics(r, bench, rf=RISK_FREE_RATE):
    """Risk numbers for one series of daily returns."""
    r = np.asarray(r, dtype=float)
    bench = np.asarray(bench, dtype=float)
    rf_daily = rf / 252

    ann_ret = float(r.mean() * 252)
    ann_vol = float(r.std(ddof=1) * np.sqrt(252))

    downside = np.minimum(r - rf_daily, 0)
    downside_dev = float(np.sqrt((downside ** 2).mean()) * np.sqrt(252))

    sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else 0.0
    sortino = (ann_ret - rf) / downside_dev if downside_dev > 0 else 0.0

    q95 = np.quantile(r, 0.05)
    q99 = np.quantile(r, 0.01)
    var95, var99 = float(-q95), float(-q99)
    cvar95 = float(-r[r <= q95].mean())
    cvar99 = float(-r[r <= q99].mean())

    beta = float(np.cov(r, bench, ddof=1)[0, 1] / bench.var(ddof=1))
    corr = float(np.corrcoef(r, bench)[0, 1])

    wealth = np.cumprod(1 + r)
    dd = wealth / np.maximum.accumulate(wealth) - 1
    max_dd = float(dd.min())
    years = len(r) / 252
    cagr = float(wealth[-1] ** (1 / years) - 1)
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    return {
        "annual_return": ann_ret,
        "cagr": cagr,
        "volatility": ann_vol,
        "downside_deviation": downside_dev,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "var_95": var95,
        "cvar_95": cvar95,
        "var_99": var99,
        "cvar_99": cvar99,
        "beta": beta,
        "correlation_spy": corr,
        "max_drawdown": max_dd,
        "current_drawdown": float(dd[-1]),
        "calmar": float(calmar),
        "worst_day": float(r.min()),
        "best_day": float(r.max()),
    }


def run_risk_analysis():
    prices, returns = get_portfolio_data("5y")
    opt = get_optimization_results()

    R = returns.values
    dates = returns.index
    spy = returns["SPY"].values

    weights = {
        name: np.array([p["allocations"][a] for a in ASSETS])
        for name, p in opt["portfolios"].items()
    }
    weights["S&P 500 (SPY)"] = np.array(
        [1.0 if a == "SPY" else 0.0 for a in ASSETS]
    )

    strategies, rolling, underwater, episodes = {}, {}, {}, {}

    for name, w in weights.items():
        # Weights held constant (rebalanced daily) over the whole window.
        r = R @ w

        strategies[name] = risk_metrics(r, spy)

        roll = pd.Series(r).rolling(RISK_WINDOW).std() * np.sqrt(252)
        rolling[name] = [None if np.isnan(v) else float(v) for v in roll]

        wealth = np.cumprod(1 + r)
        underwater[name] = [
            float(v) for v in wealth / np.maximum.accumulate(wealth) - 1
        ]
        episodes[name] = drawdown_episodes(wealth, dates)

    corr = returns.corr().values

    return {
        "assets": ASSETS,
        "start_date": str(dates[0].date()),
        "end_date": str(dates[-1].date()),
        "observations": len(returns),
        "window": RISK_WINDOW,
        "strategies": strategies,
        "dates": [str(d.date()) for d in dates],
        "rolling_volatility": rolling,
        "underwater": underwater,
        "drawdown_episodes": episodes,
        "correlation": [[float(x) for x in row] for row in corr],
        "asset_volatility": {
            a: float(returns[a].std() * np.sqrt(252)) for a in ASSETS
        },
    }


def get_risk_results():
    cached = _risk_cache.get("risk")

    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1]

    result = run_risk_analysis()
    _risk_cache["risk"] = (time.time(), result)
    return result


@app.get("/risk_data")
def risk_data():
    data = get_risk_results()
    return {
        k: v for k, v in data.items()
        if k not in ("dates", "rolling_volatility", "underwater")
    }


def time_series_chart(palette, dates, series, y_fmt, y_label, label,
                      zero_line=False):
    """Line chart of several daily series sharing one date axis."""
    width, height = 760, 300
    left, right, top, bottom = 66, 24, 16, 46

    count = len(dates)
    step = max(1, count // 300)
    idx = list(range(0, count, step))
    if idx[-1] != count - 1:
        idx.append(count - 1)

    values = [
        v for s in series.values() for v in s if v is not None
    ]
    ymin, ymax = min(values), max(values)
    if zero_line:
        ymax = max(ymax, 0)
    pad = (ymax - ymin) * 0.06 or 0.01
    ymin, ymax = ymin - pad, ymax + pad

    year_ticks, last = [], None
    for i, d in enumerate(dates):
        if d[:4] != last:
            year_ticks.append((i, d[:4]))
            last = d[:4]
    if len(year_ticks) > 1 and year_ticks[1][0] < count * 0.06:
        year_ticks = year_ticks[1:]

    axes, x_pos, y_pos = svg_axes(
        palette, width, height, left, right, top, bottom,
        0, count - 1, ymin, ymax,
        lambda v: "", y_fmt, "", y_label, x_ticks=year_ticks
    )

    svg = (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="{label}">{axes}'
    )

    if zero_line:
        svg += (
            f'<line x1="{left}" y1="{y_pos(0):.1f}" x2="{width-right}" '
            f'y2="{y_pos(0):.1f}" stroke="{palette["muted"]}" '
            f'stroke-dasharray="3 3"/>'
        )

    for name, s in series.items():
        pts = " ".join(
            f"{x_pos(i):.1f},{y_pos(s[i]):.1f}"
            for i in idx if s[i] is not None
        )
        dash = ' stroke-dasharray="6 4"' if name == "S&P 500 (SPY)" else ""
        svg += (
            f'<polyline points="{pts}" fill="none" '
            f'stroke="{POINT_COLORS[name]}" stroke-width="1.8" '
            f'stroke-linejoin="round"{dash}/>'
        )

    return svg + "</svg>"


def corr_color(v):
    """Amber for positive correlation, blue for negative."""
    a = min(abs(v), 1.0) * 0.85
    if v >= 0:
        return f"rgba(255,176,0,{a:.2f})"
    return f"rgba(69,165,232,{a:.2f})"


@app.get("/risk_dashboard")
def risk_dashboard(theme: str = "dark", raw: bool = False):
    data = get_risk_results()
    strategies = data["strategies"]
    names = list(strategies.keys())

    if raw:
        rows = []
        for n, m in strategies.items():
            rows.append({
                "strategy": n,
                "volatility": round(m["volatility"] * 100, 2),
                "sharpe": round(m["sharpe"], 3),
                "sortino": round(m["sortino"], 3),
                "var_95_1d": round(m["var_95"] * 100, 3),
                "cvar_95_1d": round(m["cvar_95"] * 100, 3),
                "var_99_1d": round(m["var_99"] * 100, 3),
                "cvar_99_1d": round(m["cvar_99"] * 100, 3),
                "beta_spy": round(m["beta"], 3),
                "max_drawdown": round(m["max_drawdown"] * 100, 2),
                "current_drawdown": round(m["current_drawdown"] * 100, 2),
                "calmar": round(m["calmar"], 3),
            })
        return JSONResponse(content=rows)

    palette = get_palette(theme)
    focus = "Maximum Sharpe"
    fm = strategies[focus]

    # KPI strip for the Max Sharpe portfolio.
    kpis = [
        ("Sortino ratio", f"{fm['sortino']:.2f}", "return per unit of downside risk"),
        ("1-day VaR 95%", f"{fm['var_95']:.2%}",
         f"${fm['var_95'] * RISK_NOTIONAL:,.0f} on $1M"),
        ("1-day CVaR 95%", f"{fm['cvar_95']:.2%}",
         f"${fm['cvar_95'] * RISK_NOTIONAL:,.0f} avg loss on bad days"),
        ("Beta to SPY", f"{fm['beta']:.2f}",
         f"correlation {fm['correlation_spy']:.2f}"),
        ("Max drawdown", signed(fm["max_drawdown"]),
         f"now {fm['current_drawdown']:.1%} from peak"),
    ]
    kpi_html = "".join(
        f'<div class="card"><div class="muted">{k}</div>'
        f'<div class="value">{v}</div><div class="muted">{s}</div></div>'
        for k, v, s in kpis
    )

    # Full risk table.
    def best(key, highest=True):
        vals = {n: strategies[n][key] for n in names}
        return (max if highest else min)(vals, key=vals.get)

    best_map = {
        "sharpe": best("sharpe"),
        "sortino": best("sortino"),
        "var_95": best("var_95", False),
        "cvar_95": best("cvar_95", False),
        "var_99": best("var_99", False),
        "cvar_99": best("cvar_99", False),
        "max_drawdown": best("max_drawdown"),
        "calmar": best("calmar"),
    }

    def cell(n, key, text):
        if best_map.get(key) == n:
            return f"<td><b>{text}</b></td>"
        return f"<td>{text}</td>"

    risk_rows = ""
    for n in names:
        m = strategies[n]
        risk_rows += (
            f'<tr><td><i class="dot" style="background:{POINT_COLORS[n]}">'
            f'</i>{n}</td>'
            f"<td>{m['volatility']:.2%}</td>"
            + cell(n, "sharpe", f"{m['sharpe']:.2f}")
            + cell(n, "sortino", f"{m['sortino']:.2f}")
            + cell(n, "var_95", f"{m['var_95']:.2%}")
            + cell(n, "cvar_95", f"{m['cvar_95']:.2%}")
            + cell(n, "var_99", f"{m['var_99']:.2%}")
            + cell(n, "cvar_99", f"{m['cvar_99']:.2%}")
            + f"<td>{m['beta']:.2f}</td>"
            + cell(n, "max_drawdown", signed(m["max_drawdown"], "{:.1%}"))
            + cell(n, "calmar", f"{m['calmar']:.2f}")
            + "</tr>"
        )

    # Correlation matrix heatmap.
    corr = data["correlation"]
    head = "".join(f"<th>{a}</th>" for a in ASSETS)
    corr_rows = ""
    for i, a in enumerate(ASSETS):
        corr_rows += f"<tr><td><b>{a}</b></td>"
        for j in range(len(ASSETS)):
            v = corr[i][j]
            corr_rows += (
                f'<td class="hm" style="background:{corr_color(v)}">'
                f"{v:.2f}</td>"
            )
        corr_rows += (
            f"<td>{data['asset_volatility'][a]:.1%}</td></tr>"
        )

    # Charts.
    vol_chart = time_series_chart(
        palette, data["dates"], data["rolling_volatility"],
        lambda v: f"{v:.0%}", "Annualized volatility",
        "Rolling volatility"
    )
    dd_chart = time_series_chart(
        palette, data["dates"], data["underwater"],
        lambda v: f"{v:.0%}", "Drawdown from peak",
        "Drawdown", zero_line=True
    )

    # Worst drawdown episodes.
    ep_rows = ""
    for e in data["drawdown_episodes"][focus]:
        ep_rows += (
            f"<tr><td>{e['peak']}</td><td>{e['trough']}</td>"
            f"<td>{e['recovery']}</td>"
            f"<td>{signed(e['depth'], '{:.1%}')}</td>"
            f"<td>{e['days_to_trough']}</td><td>{e['days_total']}</td></tr>"
        )

    body = f"""
    <h2>Risk Analytics</h2>
    <div class="muted">
        Daily data | {data['start_date']} to {data['end_date']}
        | {data['observations']} observations | headline figures for {focus}
    </div>

    <div class="grid">{kpi_html}</div>

    <h3>Risk Summary by Strategy</h3>
    <table>
        <tr>
            <th>Strategy</th><th>Vol</th><th>Sharpe</th><th>Sortino</th>
            <th>VaR 95</th><th>CVaR 95</th><th>VaR 99</th><th>CVaR 99</th>
            <th>Beta</th><th>Max DD</th><th>Calmar</th>
        </tr>
        {risk_rows}
    </table>
    <p class="muted">
        Bold = best in column. VaR and CVaR are 1-day historical losses
        (positive number = loss). CVaR is the average loss on days worse than VaR.
    </p>

    <h3>Rolling {data['window']}-Day Volatility</h3>
    <div class="chart">{vol_chart}</div>
    <div class="legend">{legend_html(names)}</div>

    <h3>Drawdown (Underwater Chart)</h3>
    <div class="chart">{dd_chart}</div>
    <div class="legend">{legend_html(names)}</div>

    <h3>Worst Drawdowns: {focus}</h3>
    <table>
        <tr>
            <th>Peak</th><th>Trough</th><th>Recovered</th>
            <th>Depth</th><th>Days to trough</th><th>Total days</th>
        </tr>
        {ep_rows}
    </table>

    <h3>Correlation Matrix (daily returns)</h3>
    <table class="corr">
        <tr><th>Asset</th>{head}<th>Ann. vol</th></tr>
        {corr_rows}
    </table>
    <p class="muted">
        Amber = move together, blue = move opposite. Lower correlation
        between holdings means better diversification.
    </p>

    <h3>Risk Methodology</h3>
    <div class="method">
        <p><b>Portfolios:</b> Optimizer weights held constant over the window,
        rebalanced daily. SPY shown as the benchmark.</p>
        <p><b>Sortino:</b> (annual return - 4%) / downside deviation, where
        downside deviation only counts days below the daily risk-free rate.</p>
        <p><b>VaR / CVaR:</b> Historical simulation on daily returns, no
        distribution assumed.</p>
        <p><b>Beta:</b> Covariance with SPY divided by SPY variance.</p>
        <p><b>Calmar:</b> CAGR divided by the absolute max drawdown.</p>
    </div>
    <p class="muted">
        Important: Optimizer weights were fit on this same window, so these
        risk numbers are in-sample and look better than a real investor would
        have seen. Use the Backtest widget for out-of-sample results.
    </p>
    """

    return make_page(theme, body, "RISK", "Risk Analytics")


# ------------------------------------------
# STYLING
# ------------------------------------------

def get_palette(theme):
    if theme == "light":
        return {
            "bg": "#f4f6f8",
            "card": "#ffffff",
            "text": "#101820",
            "muted": "#5b6b7a",
            "border": "#d5dde5",
            "amber": "#b26b00",
            "up": "#0a8f4f",
            "down": "#c62828",
            "bar": "#e9edf1"
        }

    return {
        "bg": "#000000",
        "card": "#0b0f14",
        "text": "#e6edf3",
        "muted": "#8a99a8",
        "border": "#1c2630",
        "amber": "#ffb000",
        "up": "#00d26a",
        "down": "#ff4d4d",
        "bar": "#11171d"
    }


def signed(value, fmt="{:.2%}"):
    """Format a number and color it green when positive, red when negative."""
    css = "pos" if value > 0 else "neg" if value < 0 else ""
    return f'<span class="{css}">{fmt.format(value)}</span>'


def ticker_tape():
    """One line of last price and daily change for every ETF."""
    try:
        prices, _ = get_portfolio_data("5y")
    except Exception:
        return ""

    items = ""

    for ticker in ASSETS:
        close = prices[ticker]
        last = float(close.iloc[-1])
        change = float(close.iloc[-1] / close.iloc[-2] - 1)
        arrow = "&#9650;" if change >= 0 else "&#9660;"
        css = "pos" if change >= 0 else "neg"

        items += (
            f'<span class="tk"><b>{ticker}</b> {last:,.2f} '
            f'<span class="{css}">{arrow} {change:+.2%}</span></span>'
        )

    as_of = prices.index[-1].strftime("%d %b %Y").upper()

    return f'<div class="tape">{items}<span class="tk muted">CLOSE {as_of}</span></div>'


PAGE_CSS = """
:root {
    --bg: __BG__;
    --card: __CARD__;
    --text: __TEXT__;
    --mut: __MUTED__;
    --bd: __BORDER__;
    --amber: __AMBER__;
    --up: __UP__;
    --down: __DOWN__;
    --bar: __BAR__;
}
* { box-sizing: border-box; }
body {
    margin: 0;
    padding: 0 0 24px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-monospace, 'SF Mono', SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
    line-height: 1.45;
    font-variant-numeric: tabular-nums;
}
.page { padding: 14px 18px 0; }

/* Terminal command bar */
.termbar {
    display: flex;
    align-items: center;
    gap: 14px;
    background: var(--bar);
    border-bottom: 1px solid var(--bd);
    padding: 6px 18px;
    font-size: 11px;
    letter-spacing: .06em;
    text-transform: uppercase;
    white-space: nowrap;
    overflow: hidden;
}
.fn {
    background: var(--amber);
    color: #000;
    font-weight: 700;
    padding: 2px 8px;
}
.go { color: var(--amber); font-weight: 700; }
.termbar .spacer { flex: 1; }
.mkt i {
    display: inline-block;
    width: 7px; height: 7px;
    border-radius: 50%;
    margin-right: 6px;
    background: var(--mut);
}
.mkt.open i { background: var(--up); box-shadow: 0 0 6px var(--up); }
.mkt.closed i { background: var(--down); }

/* Ticker tape */
.tape {
    display: flex;
    gap: 22px;
    padding: 5px 18px;
    border-bottom: 1px solid var(--bd);
    font-size: 11px;
    white-space: nowrap;
    overflow-x: auto;
    scrollbar-width: none;
}
.tape::-webkit-scrollbar { display: none; }
.tk b { color: var(--amber); margin-right: 4px; }

h2 {
    font-size: 15px;
    letter-spacing: .12em;
    text-transform: uppercase;
    margin: 0 0 6px;
    color: var(--amber);
    font-weight: 700;
}
h3 {
    font-size: 11px;
    letter-spacing: .12em;
    text-transform: uppercase;
    color: var(--text);
    margin: 22px 0 10px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--bd);
    font-weight: 700;
}
h3::before { content: ""; display: inline-block; width: 3px; height: 10px; background: var(--amber); margin-right: 8px; vertical-align: -1px; }
.muted { color: var(--mut); font-size: 11px; }
p.muted { line-height: 1.6; margin: 10px 0; }
.pos { color: var(--up); }
.neg { color: var(--down); }

.grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 1px;
    background: var(--bd);
    border: 1px solid var(--bd);
    margin: 16px 0;
}
.card { background: var(--card); padding: 12px 14px; min-width: 0; }
.card > .muted:first-child { text-transform: uppercase; letter-spacing: .1em; font-size: 10px; }
.value { font-size: 22px; font-weight: 700; margin: 6px 0; }
.stats { display: flex; flex-wrap: wrap; gap: 12px; color: var(--mut); font-size: 11px; }

table { border-collapse: collapse; width: 100%; font-size: 12px; }
th, td { padding: 7px 9px; border-bottom: 1px solid var(--bd); text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th {
    color: var(--mut);
    font-size: 10px;
    letter-spacing: .1em;
    text-transform: uppercase;
    font-weight: 600;
    background: var(--bar);
}
tr:nth-child(even) td { background: rgba(128, 128, 128, 0.04); }
tr:hover td { background: rgba(255, 176, 0, 0.08); }
td b { color: var(--amber); }

.dot { width: 9px; height: 9px; display: inline-block; margin-right: 8px; }
.chart { background: var(--card); border: 1px solid var(--bd); padding: 8px; overflow: hidden; }
.chart svg { display: block; max-height: 380px; margin: 0 auto; }
table.corr td.hm { text-align: center; color: var(--text); font-weight: 600; }
.legend {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    margin-top: 10px;
    color: var(--mut);
    font-size: 11px;
}
.legend span { display: flex; align-items: center; gap: 6px; }
.legend i { width: 9px; height: 9px; display: inline-block; }
.method {
    background: var(--card);
    border: 1px solid var(--bd);
    border-left: 3px solid var(--amber);
    padding: 10px 16px;
    line-height: 1.6;
}
.method b { color: var(--amber); }
::selection { background: var(--amber); color: #000; }
@media (max-width: 600px) {
    .page { padding: 12px 12px 0; }
    table { font-size: 10px; }
    th, td { padding: 6px 4px; }
}
"""

TERMBAR_JS = """
<script>
(function () {
    function tick() {
        var now = new Date();
        var ny = new Date(now.toLocaleString("en-US", { timeZone: "America/New_York" }));
        var mins = ny.getHours() * 60 + ny.getMinutes();
        var day = ny.getDay();
        // Regular session 9:30 to 16:00 ET, Monday to Friday (holidays not checked).
        var open = day >= 1 && day <= 5 && mins >= 570 && mins < 960;
        var mkt = document.getElementById("mkt");
        if (mkt) {
            mkt.className = "mkt " + (open ? "open" : "closed");
            mkt.innerHTML = "<i></i>US MKT " + (open ? "OPEN" : "CLOSED");
        }
        var clk = document.getElementById("clk");
        if (clk) {
            clk.textContent = now.toLocaleTimeString("en-US", {
                timeZone: "America/New_York", hour12: false
            }) + " NY";
        }
    }
    tick();
    setInterval(tick, 1000);
    try { if (window.top === window.self) { var h = document.getElementById("homelink"); if (h && location.pathname !== "/") h.style.display = ""; } } catch (e) {}
})();
</script>
"""


def make_page(theme, body, code="PORT", label="Portfolio Analytics"):
    c = get_palette(theme)
    css = PAGE_CSS

    for key, value in c.items():
        css = css.replace("__" + key.upper() + "__", value)

    termbar = (
        '<div class="termbar">'
        f'<span class="fn">{code}</span>'
        '<span class="go">&lt;GO&gt;</span>'
        f'<span>{label}</span>'
        '<a id="homelink" href="/" style="display:none;color:var(--amber);text-decoration:none">&larr; ALL TOOLS</a>'
        '<span class="spacer"></span>'
        f'<span style="color:var(--mut)">{DATA_SOURCE["label"]}{" " + DATA_SOURCE["as_of"] if DATA_SOURCE["as_of"] else ""}</span>'
        '<span id="mkt" class="mkt"><i></i>US MKT</span>'
        '<span id="clk"></span>'
        '</div>'
    )

    page = (
        "<!DOCTYPE html><html><head>"
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<style>" + css + "</style></head><body>"
        + termbar
        + ticker_tape()
        + '<div class="page">' + body + "</div>"
        + TERMBAR_JS
        + "</body></html>"
    )

    return HTMLResponse(page)
