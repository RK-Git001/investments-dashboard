import datetime as dt
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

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


def _pct_return(series: pd.Series) -> float | None:
    s = series.dropna()
    if len(s) < 2 or float(s.iloc[0]) == 0.0:
        return None
    return round((float(s.iloc[-1]) / float(s.iloc[0]) - 1.0) * 100.0, 2)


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


if __name__ == "__main__":
    main()
