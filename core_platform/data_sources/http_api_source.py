"""Generic HTTP REST financial API adapter for easy third-party data integration."""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import requests

from .base import STANDARD_COLUMNS, BaseMarketDataSource, normalize_code


class GenericHTTPDataSource(BaseMarketDataSource):
    """Connects to any REST API returning JSON OHLCV rows via configurable field_map."""

    source_name = "http_api"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        rows_key: str = "data",
        field_map: dict[str, str] | None = None,
        timeout: int = 15,
    ) -> None:
        self.base_url = (base_url or os.getenv("CUSTOM_FINANCE_API_URL", "")).rstrip("/")
        self.api_key = api_key or os.getenv("CUSTOM_FINANCE_API_KEY", "")
        self.rows_key = rows_key
        self.timeout = timeout
        self.field_map = field_map or {
            "date": "date",
            "raw_open": "open",
            "raw_high": "high",
            "raw_low": "low",
            "raw_close": "close",
            "volume_lots": "volume",
            "amount": "amount",
            "nav": "nav",
        }
        if not self.base_url:
            raise ValueError("CUSTOM_FINANCE_API_URL is not configured.")

    def fetch_etf_history(
        self,
        code: str,
        start_date: str,
        end_date: str,
        include_nav: bool = True,
    ) -> pd.DataFrame:
        norm = normalize_code(code)
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = requests.get(
            f"{self.base_url}/etf/history",
            params={"code": norm, "start_date": start_date, "end_date": end_date, "include_nav": include_nav},
            headers=headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        rows: list[dict[str, Any]] = payload.get(self.rows_key, payload) if isinstance(payload, dict) else payload
        if not rows:
            raise RuntimeError(f"HTTP API returned empty rows for {norm}")
        df = pd.DataFrame(rows)
        rename = {src: dst for dst, src in self.field_map.items() if src in df.columns}
        df = df.rename(columns=rename)
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        for col in ("open", "high", "low", "close"):
            if f"hfq_{col}" not in df.columns:
                df[f"hfq_{col}"] = df[f"raw_{col}"]
        for col in ("amount", "nav", "ljjz", "premium_rate"):
            if col not in df.columns:
                df[col] = np.nan
        df["code"] = norm
        return df[STANDARD_COLUMNS].sort_values("date").reset_index(drop=True)
