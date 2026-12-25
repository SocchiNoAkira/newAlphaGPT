"""Ready-to-wire Tushare Pro adapter (requires TUSHARE_TOKEN in .env)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .base import STANDARD_COLUMNS, BaseMarketDataSource, normalize_code


class TushareProDataSource(BaseMarketDataSource):
    source_name = "tushare"

    def __init__(self, token: str | None = None) -> None:
        self.token = token or os.getenv("TUSHARE_TOKEN", "")
        if not self.token:
            raise ValueError("TUSHARE_TOKEN is not set. Add it to .env or pass token=... to TushareProDataSource.")

    def fetch_etf_history(
        self,
        code: str,
        start_date: str,
        end_date: str,
        include_nav: bool = True,
    ) -> pd.DataFrame:
        import tushare as ts

        norm = normalize_code(code)
        pro = ts.pro_api(self.token)
        s_str = pd.to_datetime(start_date).strftime("%Y%m%d")
        e_str = pd.to_datetime(end_date).strftime("%Y%m%d")

        daily = pro.fund_daily(ts_code=norm, start_date=s_str, end_date=e_str)
        if daily is None or daily.empty:
            raise RuntimeError(f"Tushare fund_daily returned empty for {norm}")
        adj = pro.fund_adj(ts_code=norm, start_date=s_str, end_date=e_str)
        df = daily.sort_values("trade_date").reset_index(drop=True)
        if adj is not None and not adj.empty:
            df = df.merge(adj[["trade_date", "adj_factor"]], on="trade_date", how="left")
            df["adj_factor"] = df["adj_factor"].ffill().bfill().fillna(1.0)
        else:
            df["adj_factor"] = 1.0

        df["date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
        df["raw_open"] = df["open"].astype(float)
        df["raw_high"] = df["high"].astype(float)
        df["raw_low"] = df["low"].astype(float)
        df["raw_close"] = df["close"].astype(float)
        df["hfq_open"] = df["raw_open"] * df["adj_factor"]
        df["hfq_high"] = df["raw_high"] * df["adj_factor"]
        df["hfq_low"] = df["raw_low"] * df["adj_factor"]
        df["hfq_close"] = df["raw_close"] * df["adj_factor"]
        df["volume_lots"] = df["vol"].astype(float)
        df["amount"] = df["amount"].astype(float) * 1000.0  # Tushare amount is in 1,000 CNY
        df["nav"] = np.nan
        df["ljjz"] = np.nan
        df["premium_rate"] = np.nan

        if include_nav:
            nav_df = pro.fund_nav(ts_code=norm, start_date=s_str, end_date=e_str)
            if nav_df is not None and not nav_df.empty:
                nav_df = nav_df.rename(columns={"nav_date": "date", "unit_nav": "nav", "accum_nav": "ljjz"})
                nav_df["date"] = pd.to_datetime(nav_df["date"]).dt.strftime("%Y-%m-%d")
                nav_df = nav_df.drop_duplicates("date").sort_values("date")
                df = df.drop(columns=["nav", "ljjz"]).merge(nav_df[["date", "nav", "ljjz"]], on="date", how="left")
                df["nav"] = df["nav"].ffill()
                df["ljjz"] = df["ljjz"].ffill()
                prev_nav = df["nav"].shift(1)
                df["premium_rate"] = np.where(prev_nav > 0, (df["raw_close"] - prev_nav) / prev_nav, np.nan)

        df["code"] = norm
        return df[STANDARD_COLUMNS].sort_values("date").reset_index(drop=True)
