import json
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf

NY_TZ = ZoneInfo("America/New_York")


def downsample(vals, max_points=60):
    clean = [round(float(v), 2) for v in vals if pd.notna(v)]
    if len(clean) <= max_points:
        return clean
    idx = np.linspace(0, len(clean) - 1, max_points).astype(int)
    return [clean[i] for i in idx]


def fetch_intraday_1d(ticker: str, max_points=80) -> list[float]:
    """Return closing prices for the most recent trading session (5m bars)."""
    try:
        hist = yf.Ticker(ticker).history(period="5d", interval="5m", prepost=False)
        if hist is None or hist.empty or "Close" not in hist:
            return []
        closes = hist["Close"].dropna()
        if closes.empty:
            return []
        idx = pd.to_datetime(closes.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert(NY_TZ)
        latest_date = idx[-1].date()
        session = closes[idx.date == latest_date]
        return downsample(session.tolist(), max_points=max_points)
    except Exception:
        return []


with open("tickers.json", "r", encoding="utf-8") as f:
    config = json.load(f)

blocks = config["blocks"]
tickers = list(dict.fromkeys(t for b in blocks for t in b["tickers"]))

print(f"Fetching data for {len(tickers)} tickers...")
hist = yf.download(
    tickers,
    period="max",
    group_by="ticker",
    auto_adjust=False,
    threads=True,
    progress=False,
)

names = {}
live = {}
metrics = {}
charts = {"1D": {}, "1M": {}, "YTD": {}, "3M": {}, "1Y": {}, "5Y": {}}

now_ny = datetime.now(NY_TZ)

for t in tickers:
    try:
        if len(tickers) == 1:
            series = hist["Close"].dropna() if "Close" in hist else pd.Series(dtype=float)
        else:
            t_df = hist[t] if t in hist.columns.get_level_values(0) else pd.DataFrame()
            series = t_df["Close"].dropna() if "Close" in t_df else pd.Series(dtype=float)
    except Exception:
        series = pd.Series(dtype=float)

    max_date = None
    if not series.empty:
        idx = pd.to_datetime(series.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        series = pd.Series(series.values, index=idx).sort_index()
        max_date = series.index.max()

        ytd_start = pd.Timestamp(year=max_date.year, month=1, day=1)

        s_1m = series.loc[series.index >= (max_date - pd.DateOffset(months=1))]
        s_ytd = series.loc[series.index >= ytd_start]
        s_3m = series.loc[series.index >= (max_date - pd.DateOffset(months=3))]
        s_1y = series.loc[series.index >= (max_date - pd.DateOffset(years=1))]
        s_3y = series.loc[series.index >= (max_date - pd.DateOffset(years=3))]
        s_5y = series.loc[series.index >= (max_date - pd.DateOffset(years=5))]

        metrics[t] = {
            "high_1m": round(float(s_1m.max()), 4) if len(s_1m) else None,
            "low_1m": round(float(s_1m.min()), 4) if len(s_1m) else None,
            "high_ytd": round(float(s_ytd.max()), 4) if len(s_ytd) else None,
            "low_ytd": round(float(s_ytd.min()), 4) if len(s_ytd) else None,
            "high_3m": round(float(s_3m.max()), 4) if len(s_3m) else None,
            "low_3m": round(float(s_3m.min()), 4) if len(s_3m) else None,
            "high_12m": round(float(s_1y.max()), 4) if len(s_1y) else None,
            "low_12m": round(float(s_1y.min()), 4) if len(s_1y) else None,
            "high_3y": round(float(s_3y.max()), 4) if len(s_3y) else None,
            "low_3y": round(float(s_3y.min()), 4) if len(s_3y) else None,
            "high_5y": round(float(s_5y.max()), 4) if len(s_5y) else None,
            "low_5y": round(float(s_5y.min()), 4) if len(s_5y) else None,
            "high_all": round(float(series.max()), 4) if len(series) else None,
            "low_all": round(float(series.min()), 4) if len(series) else None,
        }
        charts["1M"][t] = downsample(s_1m.values, 40)
        charts["YTD"][t] = downsample(s_ytd.values, 50)
        charts["3M"][t] = downsample(s_3m.values, 50)
        charts["1Y"][t] = downsample(s_1y.values, 60)
        charts["5Y"][t] = downsample(s_5y.values, 60)
    else:
        metrics[t] = {
            "high_1m": None,
            "low_1m": None,
            "high_ytd": None,
            "low_ytd": None,
            "high_3m": None,
            "low_3m": None,
            "high_12m": None,
            "low_12m": None,
            "high_3y": None,
            "low_3y": None,
            "high_5y": None,
            "low_5y": None,
            "high_all": None,
            "low_all": None,
        }
        charts["1M"][t] = []
        charts["YTD"][t] = []
        charts["3M"][t] = []
        charts["1Y"][t] = []
        charts["5Y"][t] = []

    charts["1D"][t] = fetch_intraday_1d(t)

    price = float(series.iloc[-1]) if not series.empty else None
    prev_close = float(series.iloc[-2]) if len(series) >= 2 else None
    ts_str = f"{max_date.strftime('%Y-%m-%d')} 16:00" if max_date is not None else "N/A"
    name = t

    try:
        tk = yf.Ticker(t)
        info = tk.info or {}
        name = info.get("shortName") or info.get("longName") or t
        fi = tk.fast_info
        lp = fi.get("lastPrice")
        pc = fi.get("previousClose")
        if lp is not None:
            price = float(lp)
        if pc is not None:
            prev_close = float(pc)

        intraday = tk.history(period="5d", interval="1m")
        if not intraday.empty:
            last_dt = intraday.index[-1]
            if hasattr(last_dt, "tz_convert") and last_dt.tzinfo is not None:
                ts_str = last_dt.tz_convert(NY_TZ).strftime("%Y-%m-%d %H:%M")
            else:
                ts_str = pd.Timestamp(last_dt).strftime("%Y-%m-%d %H:%M")
        else:
            daily = tk.history(period="5d")
            if not daily.empty:
                last_dt = daily.index[-1]
                if hasattr(last_dt, "tz_convert") and last_dt.tzinfo is not None:
                    dt_ny = last_dt.tz_convert(NY_TZ)
                    if dt_ny.hour == 0 and dt_ny.minute == 0:
                        ts_str = f"{dt_ny.strftime('%Y-%m-%d')} 16:00"
                    else:
                        ts_str = dt_ny.strftime("%Y-%m-%d %H:%M")
                else:
                    ts_str = f"{pd.Timestamp(last_dt).strftime('%Y-%m-%d')} 16:00"
    except Exception:
        pass

    chg_pct = ((price / prev_close) - 1) * 100 if (price is not None and prev_close) else 0.0
    names[t] = name
    live[t] = {
        "price": round(price, 4) if price is not None else None,
        "change_pct": round(chg_pct, 4),
        "timestamp": ts_str,
    }

output = {
    "updated_at": now_ny.strftime("%Y-%m-%d %H:%M:%S NY"),
    "blocks": blocks,
    "names": names,
    "live": live,
    "metrics": metrics,
    "charts": charts,
}

with open("data.json", "w", encoding="utf-8") as f:
    json.dump(output, f)

print(f"Wrote data.json at {output['updated_at']}")
