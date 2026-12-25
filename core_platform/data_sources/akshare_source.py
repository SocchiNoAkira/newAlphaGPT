"""Pluggable AkShare adapter with automatic fallback to TencentEastMoneyDataSource."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import STANDARD_COLUMNS, BaseMarketDataSource, normalize_code
from .tencent_em_source import TencentEastMoneyDataSource


class AkShareDataSource(BaseMarketDataSource):
    """Uses AkShare (EastMoney wrapper) when reachable; transparently falls back to Tencent+EM NAV."""

    source_name = "akshare"

    def __init__(self, fallback_to_tencent: bool = True) -> None:
        self.fallback_to_tencent = fallback_to_tencent
        self._fallback = TencentEastMoneyDataSource()

    def fetch_etf_history(
        self,
        code: str,
        start_date: str,
        end_date: str,
        include_nav: bool = True,
    ) -> pd.DataFrame:
        norm = normalize_code(code)
        symbol = norm.split(".")[0]
        s_compact = pd.to_datetime(start_date).strftime("%Y%m%d")
        e_compact = pd.to_datetime(end_date).strftime("%Y%m%d")
        try:
            import akshare as ak

            raw = ak.fund_etf_hist_em(symbol=symbol, period="daily", start_date=s_compact, end_date=e_compact, adjust="")
            hfq = ak.fund_etf_hist_em(symbol=symbol, period="daily", start_date=s_compact, end_date=e_compact, adjust="hfq")
            if raw is None or raw.empty or hfq is None or hfq.empty:
                raise RuntimeError("AkShare returned empty data")

            raw_df = raw.rename(columns={
                "日期": "date", "开盘": "raw_open", "收盘": "raw_close",
                "最高": "raw_high", "最低": "raw_low", "成交量": "volume_lots", "成交额": "amount",
            })[["date", "raw_open", "raw_high", "raw_low", "raw_close", "volume_lots", "amount"]]
            hfq_df = hfq.rename(columns={
                "日期": "date", "开盘": "hfq_open", "收盘": "hfq_close",
                "最高": "hfq_high", "最低": "hfq_low",
            })[["date", "hfq_open", "hfq_high", "hfq_low", "hfq_close"]]
            raw_df["date"] = pd.to_datetime(raw_df["date"]).dt.strftime("%Y-%m-%d")
            hfq_df["date"] = pd.to_datetime(hfq_df["date"]).dt.strftime("%Y-%m-%d")
            merged = raw_df.merge(hfq_df, on="date", how="left")
            if include_nav:
                nav_df = self._fallback._fetch_em_nav(symbol, start_date, end_date)
                if not nav_df.empty:
                    merged = merged.merge(nav_df, on="date", how="left")
                    merged["nav"] = merged["nav"].ffill()
                    merged["ljjz"] = merged["ljjz"].ffill()
                    prev_nav = merged["nav"].shift(1)
                    merged["premium_rate"] = np.where(prev_nav > 0, (merged["raw_close"] - prev_nav) / prev_nav, np.nan)
                else:
                    merged["nav"], merged["ljjz"], merged["premium_rate"] = np.nan, np.nan, np.nan
            else:
                merged["nav"], merged["ljjz"], merged["premium_rate"] = np.nan, np.nan, np.nan
            merged["code"] = norm
            return merged[STANDARD_COLUMNS].sort_values("date").reset_index(drop=True)
        except Exception:
            if self.fallback_to_tencent:
                return self._fallback.fetch_etf_history(code, start_date, end_date, include_nav=include_nav)
            raise

    def fetch_reference_closes(self, code: str, count: int = 10) -> pd.DataFrame:
        return self._fallback.fetch_reference_closes(code, count=count)
