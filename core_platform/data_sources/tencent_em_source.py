"""Primary free real-data source: Tencent Finance (raw + hfq OHLCV) + EastMoney (NAV) + Sina cross-check."""
from __future__ import annotations

import json
import math
import time
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import requests

from .base import STANDARD_COLUMNS, BaseMarketDataSource, normalize_code


def _to_tencent_symbol(code: str) -> str:
    norm = normalize_code(code)
    num, exch = norm.split(".")
    return f"{'sh' if exch == 'SH' else 'sz'}{num}"


class TencentEastMoneyDataSource(BaseMarketDataSource):
    """Zero-cost, no-auth real ETF data source verified live on Windows China networks."""

    source_name = "tencent_em"
    TENCENT_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    EM_NAV_URL = "https://api.fund.eastmoney.com/f10/lsjz"
    SINA_URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"

    def __init__(self, timeout: int = 15, pause_sec: float = 0.25, max_retries: int = 3) -> None:
        self.timeout = timeout
        self.pause_sec = pause_sec
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.trust_env = False  # Direct domestic endpoints avoid flaky local proxy drops
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://fundf10.eastmoney.com/",
        }

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 2):
            try:
                resp = self.session.get(url, params=params, headers=self.headers, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = exc
                time.sleep(1.2 * (attempt + 1))
        raise RuntimeError(f"GET {url} failed after {self.max_retries} attempts: {last_err}")

    def _fetch_tencent_chunked(self, sym: str, start_date: str, end_date: str, fq: str) -> pd.DataFrame:
        """Fetch raw (fq='') or backward-adjusted (fq='hfq') daily klines in 2-year chunks.
        CRITICAL Tencent row format: [date, open, close, high, low, volume_lots].
        """
        s_dt = pd.to_datetime(start_date)
        e_dt = pd.to_datetime(end_date)
        rows: list[list[Any]] = []
        cursor = s_dt
        while cursor <= e_dt:
            chunk_end = min(cursor + pd.Timedelta(days=680), e_dt)
            beg_s = cursor.strftime("%Y-%m-%d")
            end_s = chunk_end.strftime("%Y-%m-%d")
            param = f"{sym},day,{beg_s},{end_s},640,{fq}"
            try:
                payload = self._get_json(self.TENCENT_URL, params={"param": param})
            except Exception as exc:
                # Tencent returns HTTP 501 for some pre-listing/empty date windows; treat chunk as empty and continue
                if "501" in str(exc):
                    cursor = chunk_end + pd.Timedelta(days=1)
                    time.sleep(self.pause_sec)
                    continue
                raise
            data_node = (payload or {}).get("data", {}).get(sym, {})
            if isinstance(data_node, dict):
                key = f"{fq}day" if fq else "day"
                bars = data_node.get(key) or data_node.get("day") or []
                rows.extend(bars)
            cursor = chunk_end + pd.Timedelta(days=1)
            time.sleep(self.pause_sec)

        if not rows:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume_lots"])

        parsed = []
        for r in rows:
            if len(r) < 6:
                continue
            try:
                parsed.append((
                    str(r[0])[:10],
                    float(r[1]),  # open
                    float(r[3]),  # high (index 3 in Tencent!)
                    float(r[4]),  # low  (index 4 in Tencent!)
                    float(r[2]),  # close (index 2 in Tencent!)
                    float(r[5]),  # volume in lots (100 shares)
                ))
            except (TypeError, ValueError):
                continue

        df = pd.DataFrame(parsed, columns=["date", "open", "high", "low", "close", "volume_lots"])
        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        # Filter strictly inside requested range
        df = df[(df["date"] >= s_dt.strftime("%Y-%m-%d")) & (df["date"] <= e_dt.strftime("%Y-%m-%d"))].reset_index(drop=True)
        return df

    def _fetch_em_nav(self, fund_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch real daily unit NAV (DWJZ) and cumulative NAV (LJJZ) from EastMoney."""
        page_size = 20  # EastMoney f10/lsjz caps pageSize at 20 rows reliably!
        page = 1
        records: list[dict[str, Any]] = []
        s_str = pd.to_datetime(start_date).strftime("%Y-%m-%d")
        e_str = pd.to_datetime(end_date).strftime("%Y-%m-%d")
        total_pages = 1

        while page <= total_pages and page <= 180:
            params = {
                "fundCode": fund_code,
                "pageIndex": page,
                "pageSize": page_size,
                "startDate": s_str,
                "endDate": e_str,
            }
            try:
                payload = self._get_json(self.EM_NAV_URL, params=params)
            except Exception:
                break
            if not payload or not payload.get("Data"):
                break
            if page == 1:
                total_count = int(payload.get("TotalCount") or 0)
                if total_count <= 0:
                    break
                total_pages = math.ceil(total_count / page_size)
            lsjz = payload["Data"].get("LSJZList") or []
            if len(lsjz) == 0:
                break
            for item in lsjz:
                dt = str(item.get("FSRQ", ""))[:10]
                dwjz = item.get("DWJZ")
                ljjz = item.get("LJJZ")
                if not dt or dwjz in (None, ""):
                    continue
                try:
                    records.append({
                        "date": dt,
                        "nav": float(dwjz),
                        "ljjz": float(ljjz) if ljjz not in (None, "") else np.nan,
                    })
                except ValueError:
                    continue
            page += 1
            time.sleep(0.08)

        if not records:
            return pd.DataFrame(columns=["date", "nav", "ljjz"])
        nav_df = pd.DataFrame(records).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        return nav_df

    def fetch_etf_history(
        self,
        code: str,
        start_date: str,
        end_date: str,
        include_nav: bool = True,
    ) -> pd.DataFrame:
        norm = normalize_code(code)
        fund_code = norm.split(".")[0]
        sym = _to_tencent_symbol(norm)

        raw_df = self._fetch_tencent_chunked(sym, start_date, end_date, fq="")
        if raw_df.empty:
            raise RuntimeError(f"Tencent returned empty raw history for {norm}")

        hfq_df = self._fetch_tencent_chunked(sym, start_date, end_date, fq="hfq")

        merged = raw_df.rename(columns={
            "open": "raw_open",
            "high": "raw_high",
            "low": "raw_low",
            "close": "raw_close",
        }).merge(
            hfq_df[["date", "open", "high", "low", "close"]].rename(columns={
                "open": "hfq_open",
                "high": "hfq_high",
                "low": "hfq_low",
                "close": "hfq_close",
            }),
            on="date",
            how="left",
        )

        # Guard: if Tencent hfqday lags raw day by 1 day (e.g. 518880) or has small gaps,
        # carry forward the latest valid adjustment factor (hfq_close / raw_close) causally.
        adj_factor = merged["hfq_close"] / merged["raw_close"].replace(0, np.nan)
        adj_factor = adj_factor.ffill().bfill().fillna(1.0)
        for col in ("open", "high", "low", "close"):
            missing = merged[f"hfq_{col}"].isna()
            if missing.any():
                merged.loc[missing, f"hfq_{col}"] = (merged.loc[missing, f"raw_{col}"] * adj_factor.loc[missing]).round(4)

        # Clamp minor rounding drift in hfq OHLC so high >= max(open,close) and low <= min(open,close)
        merged["hfq_high"] = merged[["hfq_high", "hfq_open", "hfq_close", "hfq_low"]].max(axis=1)
        merged["hfq_low"] = merged[["hfq_low", "hfq_open", "hfq_close", "hfq_high"]].min(axis=1)

        # Amount estimate in CNY (volume_lots * 100 shares * raw_close)
        merged["amount"] = (merged["volume_lots"] * 100.0 * merged["raw_close"]).round(2)

        # Attach real EastMoney NAV & causal premium_rate
        if include_nav:
            nav_df = self._fetch_em_nav(fund_code, start_date, end_date)
            if not nav_df.empty:
                merged = merged.merge(nav_df, on="date", how="left")
                merged["nav"] = merged["nav"].ffill()
                merged["ljjz"] = merged["ljjz"].ffill()
                # Strictly causal premium rate: compare t's close against previous available published NAV.
                # Mask split/consolidation jump days (e.g. 513100 -80.4%, 513500 -49.5%) so fake discounts never pollute signals!
                prev_nav = merged["nav"].shift(1)
                raw_chg = merged["raw_close"].pct_change().abs()
                hfq_chg = merged["hfq_close"].pct_change().abs()
                nav_chg = merged["nav"].pct_change().abs()
                split_flag = ((raw_chg > 0.25) & (hfq_chg < 0.15)) | (nav_chg > 0.25)
                split_mask = split_flag | split_flag.shift(1, fill_value=False)
                merged["premium_rate"] = np.where(
                    prev_nav.notna() & (prev_nav > 0) & (~split_mask),
                    (merged["raw_close"] - prev_nav) / prev_nav,
                    np.nan,
                )
            else:
                merged["nav"] = np.nan
                merged["ljjz"] = np.nan
                merged["premium_rate"] = np.nan
        else:
            merged["nav"] = np.nan
            merged["ljjz"] = np.nan
            merged["premium_rate"] = np.nan

        merged["code"] = norm
        merged["date"] = pd.to_datetime(merged["date"]).dt.strftime("%Y-%m-%d")
        return merged[STANDARD_COLUMNS].sort_values("date").reset_index(drop=True)

    def fetch_reference_closes(self, code: str, count: int = 10) -> pd.DataFrame:
        """Independent second-source fetch via Sina Finance for anti-fake-data cross-check."""
        sym = _to_tencent_symbol(code)
        try:
            data = self._get_json(self.SINA_URL, params={
                "symbol": sym,
                "scale": "240",
                "ma": "no",
                "datalen": str(count),
            })
            if not isinstance(data, list):
                return pd.DataFrame(columns=["date", "close"])
            rows = [{"date": str(x["day"])[:10], "close": float(x["close"])} for x in data if "day" in x and "close" in x]
            return pd.DataFrame(rows)
        except Exception:
            return pd.DataFrame(columns=["date", "close"])

    def fetch_trade_calendar(self, start_date: str, end_date: str) -> list[str]:
        """Derive real A-share ETF trading days from CSI300 ETF (510300.SH)."""
        df = self._fetch_tencent_chunked("sh510300", start_date, end_date, fq="")
        return df["date"].tolist()

    def fetch_tencent_raw_only(self, code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch raw daily klines from Tencent for instruments without hfqday (e.g. convertible bonds)."""
        norm = normalize_code(code)
        sym = _to_tencent_symbol(norm)
        raw_df = self._fetch_tencent_chunked(sym, start_date, end_date, fq="")
        if raw_df.empty:
            raise RuntimeError(f"Tencent returned empty raw history for {norm}")
        raw_df = raw_df.rename(columns={
            "open": "raw_open",
            "high": "raw_high",
            "low": "raw_low",
            "close": "raw_close",
        })
        for col in ("open", "high", "low", "close"):
            raw_df[f"hfq_{col}"] = raw_df[f"raw_{col}"]
        raw_df["raw_high"] = raw_df[["raw_high", "raw_open", "raw_close", "raw_low"]].max(axis=1)
        raw_df["raw_low"] = raw_df[["raw_low", "raw_open", "raw_close", "raw_high"]].min(axis=1)
        raw_df["hfq_high"] = raw_df["raw_high"]
        raw_df["hfq_low"] = raw_df["raw_low"]
        raw_df["amount"] = (raw_df["volume_lots"] * 100.0 * raw_df["raw_close"]).round(2)
        raw_df["nav"] = np.nan
        raw_df["ljjz"] = np.nan
        raw_df["premium_rate"] = np.nan
        raw_df["code"] = norm
        raw_df["date"] = pd.to_datetime(raw_df["date"]).dt.strftime("%Y-%m-%d")
        return raw_df[STANDARD_COLUMNS].sort_values("date").reset_index(drop=True)

    def fetch_mutual_fund_history(self, fund_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch real off-exchange mutual fund NAV history with causal dividend-reinvested hfq_close."""
        code6 = str(fund_code).strip().split(".")[0].zfill(6)
        page_size = 20  # EastMoney f10/lsjz returns max 20 rows per page!
        page = 1
        records: list[dict[str, Any]] = []
        s_str = pd.to_datetime(start_date).strftime("%Y-%m-%d")
        e_str = pd.to_datetime(end_date).strftime("%Y-%m-%d")
        total_pages = 1
        page_size = 20  # EastMoney f10/lsjz caps pageSize at 20 rows reliably!

        while page <= total_pages and page <= 200:
            params = {
                "fundCode": code6,
                "pageIndex": page,
                "pageSize": page_size,
                "startDate": s_str,
                "endDate": e_str,
            }
            payload = self._get_json(self.EM_NAV_URL, params=params)
            if not payload or not payload.get("Data"):
                break
            if page == 1:
                total_count = int(payload.get("TotalCount") or 0)
                if total_count <= 0:
                    break
                total_pages = math.ceil(total_count / page_size)
            lsjz = payload["Data"].get("LSJZList") or []
            if len(lsjz) == 0:
                break
            for item in lsjz:
                dt = str(item.get("FSRQ", ""))[:10]
                dwjz = item.get("DWJZ")
                if not dt or dwjz in (None, ""):
                    continue
                ljjz = item.get("LJJZ")
                jzzzl = item.get("JZZZL")
                try:
                    records.append({
                        "date": dt,
                        "dwjz": float(dwjz),
                        "ljjz": float(ljjz) if ljjz not in (None, "") else np.nan,
                        "jzzzl": float(jzzzl) if jzzzl not in (None, "") else np.nan,
                        "sgzt": str(item.get("SGZT", "")),
                        "shzt": str(item.get("SHZT", "")),
                    })
                except ValueError:
                    continue
            page += 1
            time.sleep(0.06)

        if not records:
            raise RuntimeError(f"EastMoney returned empty mutual fund NAV history for {code6}")

        df = pd.DataFrame(records).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        # Reconstruct strictly causal total-return hfq_close from DWJZ + JZZZL (reinvests dividends cleanly)
        dwjz_arr = df["dwjz"].values.astype(np.float64)
        jzzzl_arr = df["jzzzl"].values.astype(np.float64)
        hfq = np.zeros(len(df), dtype=np.float64)
        hfq[0] = dwjz_arr[0]
        for i in range(1, len(df)):
            if np.isfinite(jzzzl_arr[i]) and abs(jzzzl_arr[i]) < 30.0:
                hfq[i] = hfq[i - 1] * (1.0 + jzzzl_arr[i] / 100.0)
            elif dwjz_arr[i - 1] > 0:
                hfq[i] = hfq[i - 1] * (dwjz_arr[i] / dwjz_arr[i - 1])
            else:
                hfq[i] = hfq[i - 1]

        out = pd.DataFrame({
            "date": df["date"],
            "code": f"{code6}.OF",
            "raw_open": dwjz_arr,
            "raw_high": dwjz_arr,
            "raw_low": dwjz_arr,
            "raw_close": dwjz_arr,
            "hfq_open": np.round(hfq, 6),
            "hfq_high": np.round(hfq, 6),
            "hfq_low": np.round(hfq, 6),
            "hfq_close": np.round(hfq, 6),
            "volume_lots": 0.0,
            "amount": 0.0,
            "nav": dwjz_arr,
            "ljjz": df["ljjz"].ffill().values,
            "premium_rate": 0.0,
            "sgzt": df["sgzt"].values,
            "shzt": df["shzt"].values,
        })
        return out
