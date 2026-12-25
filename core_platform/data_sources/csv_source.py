"""Offline local CSV importer adapter (zero network required)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core_platform.paths import MANUAL_CSV_DIR
from .base import STANDARD_COLUMNS, BaseMarketDataSource, normalize_code


class CSVDataSource(BaseMarketDataSource):
    """Imports manually exported CSV files from TDX/THS/EastMoney placed under csv_dir."""

    source_name = "csv"

    def __init__(self, csv_dir: str | Path | None = None) -> None:
        self.csv_dir = Path(csv_dir) if csv_dir is not None else MANUAL_CSV_DIR

    def fetch_etf_history(
        self,
        code: str,
        start_date: str,
        end_date: str,
        include_nav: bool = True,
    ) -> pd.DataFrame:
        norm = normalize_code(code)
        fund_num = norm.split(".")[0]
        candidates = [
            self.csv_dir / f"{norm}.csv",
            self.csv_dir / f"{fund_num}.csv",
            self.csv_dir / f"{norm.replace('.', '_')}.csv",
        ]
        target = next((p for p in candidates if p.exists()), None)
        if target is None:
            raise FileNotFoundError(f"Local CSV not found for {norm}. Checked: {[str(p) for p in candidates]}")

        df = pd.read_csv(target)
        rename_map = {
            "日期": "date", "开盘": "raw_open", "最高": "raw_high", "最低": "raw_low",
            "收盘": "raw_close", "成交量": "volume_lots", "成交额": "amount",
            "open": "raw_open", "high": "raw_high", "low": "raw_low", "close": "raw_close",
            "volume": "volume_lots", "单位净值": "nav", "累计净值": "ljjz",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns and v not in df.columns})
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        for col in ("open", "high", "low", "close"):
            if f"hfq_{col}" not in df.columns:
                df[f"hfq_{col}"] = df[f"raw_{col}"]
        if "amount" not in df.columns:
            df["amount"] = df["volume_lots"] * 100.0 * df["raw_close"]
        for col in ("nav", "ljjz", "premium_rate"):
            if col not in df.columns:
                df[col] = np.nan
        df["code"] = norm
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].sort_values("date").reset_index(drop=True)
        return df[STANDARD_COLUMNS]
