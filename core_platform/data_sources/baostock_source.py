"""Optional free backup adapter using BaoStock (http://baostock.com)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import STANDARD_COLUMNS, BaseMarketDataSource, normalize_code


class BaoStockDataSource(BaseMarketDataSource):
    source_name = "baostock"

    def fetch_etf_history(
        self,
        code: str,
        start_date: str,
        end_date: str,
        include_nav: bool = True,
    ) -> pd.DataFrame:
        import baostock as bs

        norm = normalize_code(code)
        num, exch = norm.split(".")
        bs_code = f"{'sh' if exch == 'SH' else 'sz'}.{num}"
        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"BaoStock login failed: {lg.error_msg}")
        try:
            fields = "date,open,high,low,close,volume,amount"
            rs_raw = bs.query_history_k_data_plus(bs_code, fields, start_date=start_date, end_date=end_date, frequency="d", adjustflag="3")
            rs_hfq = bs.query_history_k_data_plus(bs_code, fields, start_date=start_date, end_date=end_date, frequency="d", adjustflag="1")
            raw_rows = []
            while rs_raw.error_code == "0" and rs_raw.next():
                raw_rows.append(rs_raw.get_row_data())
            hfq_rows = []
            while rs_hfq.error_code == "0" and rs_hfq.next():
                hfq_rows.append(rs_hfq.get_row_data())
        finally:
            bs.logout()

        if not raw_rows:
            raise RuntimeError(f"BaoStock returned empty history for {norm}")

        raw_df = pd.DataFrame(raw_rows, columns=["date", "raw_open", "raw_high", "raw_low", "raw_close", "volume", "amount"])
        hfq_df = pd.DataFrame(hfq_rows, columns=["date", "hfq_open", "hfq_high", "hfq_low", "hfq_close", "vol_h", "amt_h"])
        for c in ["raw_open", "raw_high", "raw_low", "raw_close", "volume", "amount"]:
            raw_df[c] = pd.to_numeric(raw_df[c], errors="coerce")
        for c in ["hfq_open", "hfq_high", "hfq_low", "hfq_close"]:
            hfq_df[c] = pd.to_numeric(hfq_df[c], errors="coerce")

        merged = raw_df.merge(hfq_df[["date", "hfq_open", "hfq_high", "hfq_low", "hfq_close"]], on="date", how="left")
        merged["volume_lots"] = merged["volume"] / 100.0
        merged["nav"] = np.nan
        merged["ljjz"] = np.nan
        merged["premium_rate"] = np.nan
        merged["code"] = norm
        return merged[STANDARD_COLUMNS].sort_values("date").reset_index(drop=True)
