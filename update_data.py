import datetime as dt
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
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
ROOT = Path(__file__).resolve().parent
TICKERS_PATH = ROOT / "tickers.json"
OUT_PATH = ROOT / "data.json"

PERIOD_KEYS = ["1m", "ytd", "3m", "1y", "5y"]


def _safe_series(ticker: str, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        t = yf.Ticker(ticker)
        df = t.history(period=period, interval=interval, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Close"]) if not df.empty else pd.DataFrame()


def _slice_period(df: pd.DataFrame, key: str, now_year: int) -> pd.DataFrame:
    if df.empty:
        return df
    idx = pd.to_datetime(df.index)
    end_ts = idx.max()
    if key == "1m":
        start_ts = end_ts - pd.DateOffset(months=1)
    elif key == "ytd":
        start_ts = pd.Timestamp(f"{now_year}-01-01", tz=idx.tz) if idx.tz else pd.Timestamp(f"{now_year}-01-01")
    elif key == "3m":
        start_ts = end_ts - pd.DateOffset(months=3)
    elif key == "1y":
        start_ts = end_ts - pd.DateOffset(years=1)
    elif key == "5y":
        start_ts = end_ts - pd.DateOffset(years=5)
    else:
        return df
    return df[idx >= start_ts]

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
charts = {"1D": {}, "1M": {}, "3M": {}, "1Y": {}, "5Y": {}}
def _pct_return(series: pd.Series) -> float | None:
    s = series.dropna()
    if len(s) < 2 or float(s.iloc[0]) == 0.0:
        return None
    return round((float(s.iloc[-1]) / float(s.iloc[0]) - 1.0) * 100.0, 2)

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
def _series_points(df: pd.DataFrame, limit: int = 120) -> list[dict]:
    if df.empty:
        return []
    sub = df.tail(limit)
    out = []
    for ts, row in sub.iterrows():
        label = pd.Timestamp(ts).strftime("%Y-%m-%d")
        out.append({"t": label, "v": round(float(row["Close"]), 4)})
    return out


def build_ticker_payload(symbol: str, now_year: int) -> dict | None:
    daily = _safe_series(symbol, period="5y", interval="1d")
    if daily.empty:
        return None

    intra = _safe_series(symbol, period="5d", interval="5m")
    close = daily["Close"].astype(float)
    last_price = round(float(close.iloc[-1]), 4)
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_price
    day_pct = round(((last_price / prev_close) - 1.0) * 100.0, 2) if prev_close else None

    metrics: dict[str, float | None] = {}
    charts: dict[str, list[dict]] = {}

    if not intra.empty:
        intra_close = intra["Close"].astype(float)
        charts["1D"] = _series_points(intra, limit=160)
        metrics["1d_high"] = round(float(intra["High"].max()), 4) if "High" in intra else last_price
        metrics["1d_low"] = round(float(intra["Low"].min()), 4) if "Low" in intra else last_price
else:
        metrics[t] = {
            "high_1m": None,
            "low_1m": None,
            "high_3m": None,
            "high_12m": None,
            "high_3y": None,
            "high_5y": None,
            "high_all": None,
        }
        charts["1M"][t] = []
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
        charts["1D"] = _series_points(daily, limit=10)
        metrics["1d_high"] = round(float(daily["High"].iloc[-1]), 4) if "High" in daily else last_price
        metrics["1d_low"] = round(float(daily["Low"].iloc[-1]), 4) if "Low" in daily else last_price

    for key in PERIOD_KEYS:
        sliced = _slice_period(daily, key, now_year)
        charts[key.upper()] = _series_points(sliced, limit=180)
        metrics[key] = _pct_return(sliced["Close"]) if not sliced.empty else None
        if not sliced.empty and {"High", "Low"}.issubset(sliced.columns):
            metrics[f"{key}_high"] = round(float(sliced["High"].max()), 4)
            metrics[f"{key}_low"] = round(float(sliced["Low"].min()), 4)
        elif not sliced.empty:
            metrics[f"{key}_high"] = round(float(sliced["Close"].max()), 4)
            metrics[f"{key}_low"] = round(float(sliced["Close"].min()), 4)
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
            metrics[f"{key}_high"] = None
            metrics[f"{key}_low"] = None

    return {
        "live": {
            "price": last_price,
            "change_pct": day_pct,
        },
        "metrics": metrics,
        "charts": charts,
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
def main() -> None:
    config = json.loads(TICKERS_PATH.read_text(encoding="utf-8"))
    blocks = config.get("blocks", [])
    now_year = dt.datetime.now(dt.timezone.utc).year

    unique_tickers: list[str] = []
    for block in blocks:
        for t in block.get("tickers", []):
            sym = str(t).strip()
            if sym and sym not in unique_tickers:
                unique_tickers.append(sym)

    live_map: dict[str, dict] = {}
    metrics_map: dict[str, dict] = {}
    charts_map: dict[str, dict] = {}

    for sym in unique_tickers:
        try:
            payload = build_ticker_payload(sym, now_year)
        except Exception as exc:
            print(f"[warn] failed {sym}: {exc}")
            payload = None
        if payload:
            live_map[sym] = payload["live"]
            metrics_map[sym] = payload["metrics"]
            charts_map[sym] = payload["charts"]
        else:
            print(f"[warn] no data returned for {sym}")

    out = {
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "ranges": ["1D", "1M", "YTD", "3M", "1Y", "5Y"],
        "blocks": blocks,
        "live": live_map,
        "metrics": metrics_map,
        "charts": charts_map,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")


print(f"Wrote data.json at {output['updated_at']}")
if __name__ == "__main__":
    main()
