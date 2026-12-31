import json
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf

NY_TZ = ZoneInfo("America/New_York")

with open("tickers.json", "r", encoding="utf-8") as f:
    config = json.load(f)

blocks = config["blocks"]
tickers = list(dict.fromkeys(t for b in blocks for t in b["tickers"]))

print(f"Fetching data for {len(tickers)} tickers...")
hist = yf.download(tickers, period="max", group_by="ticker", auto_adjust=False, threads=True)

names = {}
live = {}
metrics = {}
charts = {"1M": {}, "3M": {}, "1Y": {}, "5Y": {}}

def downsample(vals, max_points=60):
    clean = [round(float(v), 2) for v in vals if pd.notna(v)]
    if len(clean) <= max_points:
        return clean
    idx = np.linspace(0, len(clean) - 1, max_points).astype(int)
    return [clean[i] for i in idx]

now_ny = datetime.now(NY_TZ)

for t in tickers:
    try:
        series = hist["Close"].dropna() if len(tickers) == 1 else hist[t]["Close"].dropna()
    except Exception:
        series = pd.Series(dtype=float)

    if not series.empty:
        series.index = pd.to_datetime(series.index).tz_localize(None)
        series = series.sort_index()
        max_date = series.index.max()

        s_1m = series.loc[series.index >= (max_date - pd.DateOffset(months=1))]
        s_3m = series.loc[series.index >= (max_date - pd.DateOffset(months=3))]
        s_1y = series.loc[series.index >= (max_date - pd.DateOffset(years=1))]
        s_3y = series.loc[series.index >= (max_date - pd.DateOffset(years=3))]
        s_5y = series.loc[series.index >= (max_date - pd.DateOffset(years=5))]

        metrics[t] = {
            "high_1m": round(float(s_1m.max()), 4) if len(s_1m) else None,
            "low_1m": round(float(s_1m.min()), 4) if len(s_1m) else None,
            "high_3m": round(float(s_3m.max()), 4) if len(s_3m) else None,
            "high_12m": round(float(s_1y.max()), 4) if len(s_1y) else None,
            "high_3y": round(float(s_3y.max()), 4) if len(s_3y) else None,
            "high_5y": round(float(s_5y.max()), 4) if len(s_5y) else None,
            "high_all": round(float(series.max()), 4) if len(series) else None,
        }
        charts["1M"][t] = downsample(s_1m.values, 40)
        charts["3M"][t] = downsample(s_3m.values, 50)
        charts["1Y"][t] = downsample(s_1y.values, 60)
        charts["5Y"][t] = downsample(s_5y.values, 60)

    price = float(series.iloc[-1]) if not series.empty else None
    prev_close = float(series.iloc[-2]) if len(series) >= 2 else None
    # Default fallback always includes time (16:00 close for mutual funds / EOD)
    ts_str = f"{max_date.strftime('%Y-%m-%d')} 16:00" if not series.empty else "N/A"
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
                    # Mutual funds often stamp midnight 00:00; display 16:00 close instead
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
