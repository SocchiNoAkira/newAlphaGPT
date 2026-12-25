"""Yahoo Finance daily market & macro data source (uses host proxy via trust_env=True)."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from .base import STANDARD_COLUMNS, BaseMarketDataSource


class YahooFinanceDataSource(BaseMarketDataSource):
    """Fetches real daily OHLCV/adjclose from Yahoo Finance chart API.

    Note: on China Windows hosts where a local proxy handles overseas traffic,
    `session.trust_env = True` is required (opposite of domestic endpoints).
    """

    source_name = "yahoo"
    CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"

    def __init__(self, timeout: int = 15, pause_sec: float = 0.2, max_retries: int = 3) -> None:
        self.timeout = timeout
        self.pause_sec = pause_sec
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.trust_env = True
        self.headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    def _get_json(self, symbol: str, params: dict[str, Any]) -> dict[str, Any]:
        url = self.CHART_URL.format(symbol=symbol)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(url, params=params, headers=self.headers, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = exc
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"Yahoo GET {symbol} failed after {self.max_retries} attempts: {last_err}")

    def _parse_chart(self, payload: dict[str, Any], code: str, tz_name: str | None) -> pd.DataFrame:
        results = ((payload or {}).get("chart") or {}).get("result") or []
        if not results:
            raise RuntimeError(f"Yahoo returned empty result for {code}")
        res = results[0]
        ts = res.get("timestamp") or []
        if not ts:
            raise RuntimeError(f"Yahoo returned empty timestamps for {code}")

        quote = (res.get("indicators", {}).get("quote") or [{}])[0]
        adj_list = (res.get("indicators", {}).get("adjclose") or [{}])[0].get("adjclose")

        dt_idx = pd.to_datetime(ts, unit="s", utc=True)
        if tz_name:
            dates = dt_idx.tz_convert(tz_name).strftime("%Y-%m-%d")
        else:
            dates = dt_idx.strftime("%Y-%m-%d")

        n = len(ts)

        def _col(arr: Any, default: float = np.nan) -> np.ndarray:
            if not arr or len(arr) != n:
                return np.full(n, default, dtype=np.float64)
            return np.array([default if x is None else float(x) for x in arr], dtype=np.float64)

        raw_open = _col(quote.get("open"))
        raw_high = _col(quote.get("high"))
        raw_low = _col(quote.get("low"))
        raw_close = _col(quote.get("close"))
        volume = _col(quote.get("volume"), default=0.0)
        adj_close = _col(adj_list) if adj_list and len(adj_list) == n else raw_close.copy()

        df = pd.DataFrame({
            "date": dates,
            "raw_open": raw_open,
            "raw_high": raw_high,
            "raw_low": raw_low,
            "raw_close": raw_close,
            "adj_close": adj_close,
            "volume": np.nan_to_num(volume, nan=0.0),
        })

        df = df.dropna(subset=["raw_close"]).copy()
        # Fill occasional missing open/high/low on macro indices from close
        for c in ("raw_open", "raw_high", "raw_low"):
            df[c] = df[c].fillna(df["raw_close"])
        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

        # Compute adjustment factor safely (skip for yields like ^IRX where close can be ~0)
        valid_ratio = (df["raw_close"] > 0.05) & (df["adj_close"] > 0.0) & np.isfinite(df["adj_close"])
        adj_factor = pd.Series(np.where(valid_ratio, df["adj_close"] / df["raw_close"].replace(0, np.nan), np.nan), index=df.index)
        adj_factor = adj_factor.ffill().bfill().fillna(1.0)
        # Guard against corrupted adj ratios on macro tickers
        adj_factor = adj_factor.clip(lower=0.05, upper=20.0)

        df["hfq_open"] = (df["raw_open"] * adj_factor).round(6)
        df["hfq_high"] = (df["raw_high"] * adj_factor).round(6)
        df["hfq_low"] = (df["raw_low"] * adj_factor).round(6)
        df["hfq_close"] = (df["raw_close"] * adj_factor).round(6)

        # Clamp OHLC ordering for clean rounding
        df["raw_high"] = df[["raw_high", "raw_open", "raw_close", "raw_low"]].max(axis=1)
        df["raw_low"] = df[["raw_low", "raw_open", "raw_close", "raw_high"]].min(axis=1)
        df["hfq_high"] = df[["hfq_high", "hfq_open", "hfq_close", "hfq_low"]].max(axis=1)
        df["hfq_low"] = df[["hfq_low", "hfq_open", "hfq_close", "hfq_high"]].min(axis=1)

        df["volume_lots"] = (df["volume"] / 100.0).round(2)
        df["amount"] = (df["volume"] * df["raw_close"].abs()).round(2)
        df["nav"] = np.nan
        df["ljjz"] = np.nan
        df["premium_rate"] = np.nan
        df["code"] = code
        return df[STANDARD_COLUMNS]

    @staticmethod
    def _tz_for_code(code: str) -> str | None:
        if code.endswith((".SS", ".SZ", ".HK")):
            return "Asia/Shanghai"
        if code.endswith("=X"):
            return None
        return "America/New_York"

    def fetch_etf_history(
        self,
        code: str,
        start_date: str,
        end_date: str,
        include_nav: bool = False,
    ) -> pd.DataFrame:
        p1 = int(pd.Timestamp(start_date, tz="UTC").timestamp())
        p2 = int((pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=2)).timestamp())
        payload = self._get_json(code, {"period1": p1, "period2": p2, "interval": "1d", "includeAdjustedClose": "true"})
        df = self._parse_chart(payload, code=code, tz_name=self._tz_for_code(code))
        s_str = pd.to_datetime(start_date).strftime("%Y-%m-%d")
        e_str = pd.to_datetime(end_date).strftime("%Y-%m-%d")
        df = df[(df["date"] >= s_str) & (df["date"] <= e_str)].reset_index(drop=True)
        time.sleep(self.pause_sec)
        return df

    def fetch_reference_closes(self, code: str, count: int = 10) -> pd.DataFrame:
        try:
            payload = self._get_json(code, {"range": "1mo", "interval": "1d"})
            df = self._parse_chart(payload, code=code, tz_name=self._tz_for_code(code))
            return df[["date", "raw_close"]].rename(columns={"raw_close": "close"}).tail(count).reset_index(drop=True)
        except Exception:
            return pd.DataFrame(columns=["date", "close"])
