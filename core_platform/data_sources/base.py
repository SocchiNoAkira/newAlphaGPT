"""Abstract data-source interface, registry, and anti-fake-data integrity validator."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

STANDARD_COLUMNS = [
    "date",
    "code",
    "raw_open",
    "raw_high",
    "raw_low",
    "raw_close",
    "hfq_open",
    "hfq_high",
    "hfq_low",
    "hfq_close",
    "volume_lots",
    "amount",
    "nav",
    "ljjz",
    "premium_rate",
]


def normalize_code(code: str) -> str:
    """Normalize ETF/stock codes to uppercase standard format e.g. '510300.SH'."""
    c = str(code).strip().upper()
    if "." in c:
        return c
    if c.startswith(("SH", "SZ", "BJ")) and len(c) == 8:
        return f"{c[2:]}.{c[:2]}"
    if len(c) == 6 and c.isdigit():
        if c.startswith(("5", "6", "9", "110", "113", "118")):
            return f"{c}.SH"
        return f"{c}.SZ"
    return c


class BaseMarketDataSource(ABC):
    """Unified interface for ANY market data source (Tencent/EM, AkShare, Tushare, CSV, HTTP API, MCP)."""

    source_name: str = "base"

    @abstractmethod
    def fetch_etf_history(
        self,
        code: str,
        start_date: str,
        end_date: str,
        include_nav: bool = True,
    ) -> pd.DataFrame:
        """Return DataFrame conforming to STANDARD_COLUMNS, sorted ascending by date."""

    def fetch_reference_closes(self, code: str, count: int = 10) -> pd.DataFrame:
        """Optional independent second-source fetch returning columns ['date', 'close']."""
        return pd.DataFrame(columns=["date", "close"])

    def fetch_trade_calendar(self, start_date: str, end_date: str) -> list[str]:
        """Optional trade calendar helper returning sorted YYYY-MM-DD strings."""
        return []


class DataSourceRegistry:
    """Registry allowing tracks or configs to swap data sources without touching strategy code."""

    def __init__(self) -> None:
        self._registry: dict[str, type[BaseMarketDataSource]] = {}

    def register(self, name: str, cls: type[BaseMarketDataSource]) -> None:
        self._registry[name.lower()] = cls

    def create(self, name: str, **kwargs: Any) -> BaseMarketDataSource:
        key = name.lower()
        if key not in self._registry:
            available = ", ".join(sorted(self._registry))
            raise ValueError(f"Unknown data source '{name}'. Available: {available}")
        return self._registry[key](**kwargs)

    def list_sources(self) -> list[str]:
        return sorted(self._registry)


class DataIntegrityValidator:
    """Strict automated anti-fake-data and market-sanity validator."""

    @staticmethod
    def validate_etf_df(
        df: pd.DataFrame,
        code: str,
        min_rows: int = 60,
        max_abs_daily_ret: float = 0.35,
        is_money_market: bool = False,
        is_macro_ref: bool = False,
        board_limit_check: bool = False,
        reference_closes: pd.DataFrame | None = None,
        reference_hfq_df: pd.DataFrame | None = None,
        cross_check_source: str = "",
        cross_check_tol: float = 0.015,
    ) -> dict[str, Any]:
        issues: list[str] = []
        warnings: list[str] = []

        if df is None or df.empty:
            return {"passed": False, "code": code, "rows": 0, "issues": ["EMPTY_DATAFRAME"], "warnings": []}

        missing_cols = [c for c in STANDARD_COLUMNS if c not in df.columns]
        if missing_cols:
            issues.append(f"MISSING_COLUMNS:{missing_cols}")
            return {"passed": False, "code": code, "rows": len(df), "issues": issues, "warnings": warnings}

        work = df.copy()
        work["date"] = pd.to_datetime(work["date"])
        rows = len(work)
        if rows < min_rows:
            issues.append(f"INSUFFICIENT_ROWS:{rows}<{min_rows}")

        # Duplicate / monotonic dates
        dup_cnt = int(work["date"].duplicated().sum())
        if dup_cnt > 0:
            issues.append(f"DUPLICATE_DATES:{dup_cnt}")
        if not work["date"].is_monotonic_increasing:
            issues.append("DATES_NOT_SORTED")

        # Null & positive prices (macro yields like ^IRX may dip near 0)
        price_cols = ["raw_open", "raw_high", "raw_low", "raw_close", "hfq_open", "hfq_high", "hfq_low", "hfq_close"]
        for c in price_cols:
            vals = pd.to_numeric(work[c], errors="coerce")
            if vals.isna().any():
                issues.append(f"NAN_IN_{c}:{int(vals.isna().sum())}")
            if is_macro_ref:
                if (vals < -0.5).any():
                    issues.append(f"OUT_OF_RANGE_{c}:{int((vals < -0.5).sum())}")
            elif (vals <= 0).any():
                issues.append(f"NON_POSITIVE_{c}:{int((vals <= 0).sum())}")

        # OHLC sanity (tiny float tolerance)
        eps = 1e-4
        bad_raw_high = int((work["raw_high"] + eps < work[["raw_open", "raw_close", "raw_low"]].max(axis=1)).sum())
        bad_raw_low = int((work["raw_low"] - eps > work[["raw_open", "raw_close", "raw_high"]].min(axis=1)).sum())
        if bad_raw_high > 0 or bad_raw_low > 0:
            issues.append(f"OHLC_INCONSISTENT_RAW:high={bad_raw_high},low={bad_raw_low}")

        bad_hfq_high = int((work["hfq_high"] + eps < work[["hfq_open", "hfq_close", "hfq_low"]].max(axis=1)).sum())
        bad_hfq_low = int((work["hfq_low"] - eps > work[["hfq_open", "hfq_close", "hfq_high"]].min(axis=1)).sum())
        if bad_hfq_high > 0 or bad_hfq_low > 0:
            warnings.append(f"OHLC_ROUNDING_HFQ:high={bad_hfq_high},low={bad_hfq_low}")

        # Return sanity (on hfq_close so splits/dividends never look like crashes)
        hfq_ret = work["hfq_close"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        max_ret = float(hfq_ret.abs().max()) if len(hfq_ret) else 0.0
        if (not is_macro_ref) and max_ret > max_abs_daily_ret:
            extreme_dates = work.loc[hfq_ret.index[hfq_ret.abs() > max_abs_daily_ret], "date"].dt.strftime("%Y-%m-%d").tolist()[:5]
            issues.append(f"EXTREME_DAILY_RET:{max_ret:.4f} on {extreme_dates}")

        # A-share strict board-limit check on hfq_close (skips first 5 IPO bars)
        board_violations: list[dict[str, Any]] = []
        if board_limit_check and len(work) > 10:
            code_num = str(code).split(".")[0]
            lim = 0.205 if code_num.startswith(("300", "301", "688")) else 0.105
            ret_series = work["hfq_close"].pct_change().replace([np.inf, -np.inf], np.nan)
            ret_post_ipo = ret_series.iloc[5:]
            # ChiNext switched from 10% to 20% on 2020-08-24; allow 0.205 generally to catch split corruption
            bad_idx = ret_post_ipo[ret_post_ipo.abs() > lim].index
            if len(bad_idx) > 0:
                for bi in bad_idx[:5]:
                    board_violations.append({
                        "date": work.loc[bi, "date"].strftime("%Y-%m-%d"),
                        "ret": round(float(ret_series.loc[bi]), 5),
                    })
                issues.append(f"BOARD_LIMIT_VIOLATION:{len(bad_idx)} bars e.g. {board_violations[:3]}")

        # Anti-flatline / fake constant check (skip money-market ETFs like 511880 which intentionally hug 100)
        std_ret = float(hfq_ret.std()) if len(hfq_ret) else 0.0
        if is_macro_ref:
            if float(work["raw_close"].std()) < 1e-6:
                issues.append("FLATLINE_MACRO_SERIES")
        elif (not is_money_market) and std_ret < 1e-4:
            issues.append(f"FLATLINE_FAKE_SUSPECT:std_ret={std_ret:.6f}")

        # Negative volume check
        if (work["volume_lots"] < 0).any():
            issues.append("NEGATIVE_VOLUME")
        zero_vol_ratio = float((work["volume_lots"] == 0).mean())
        if zero_vol_ratio > 0.25:
            warnings.append(f"HIGH_ZERO_VOL_RATIO:{zero_vol_ratio:.2%}")

        # NAV coverage
        nav_cov = float(work["nav"].notna().mean())
        if nav_cov < 0.30:
            warnings.append(f"LOW_NAV_COVERAGE:{nav_cov:.1%}")

        # Cross-source verification (primary vs independent source)
        cross_check: dict[str, Any] = {
            "checked": False,
            "source": cross_check_source or "none",
            "matched_days": 0,
            "max_rel_diff": None,
        }
        if reference_closes is not None and not reference_closes.empty:
            ref = reference_closes.copy()
            ref["date"] = pd.to_datetime(ref["date"])
            ref["ref_close"] = pd.to_numeric(ref["close"], errors="coerce")
            merged = work[["date", "raw_close"]].merge(ref[["date", "ref_close"]], on="date", how="inner").dropna()
            if len(merged) >= 2:
                rel_diff = (merged["raw_close"] - merged["ref_close"]).abs() / merged["ref_close"].replace(0, np.nan)
                max_diff = float(rel_diff.max())
                cross_check = {
                    "checked": True,
                    "source": cross_check_source or "external_ref",
                    "matched_days": int(len(merged)),
                    "max_rel_diff": round(max_diff, 6),
                    "latest_date": merged["date"].max().strftime("%Y-%m-%d"),
                    "latest_primary": float(merged.sort_values("date").iloc[-1]["raw_close"]),
                    "latest_ref": float(merged.sort_values("date").iloc[-1]["ref_close"]),
                }
                if max_diff > cross_check_tol:
                    issues.append(f"CROSS_SOURCE_MISMATCH:max_rel_diff={max_diff:.4f}>{cross_check_tol}")

        # Optional sampled full-history adjusted-return cross-check
        if reference_hfq_df is not None and not reference_hfq_df.empty:
            rh = reference_hfq_df.copy()
            rh["date"] = pd.to_datetime(rh["date"])
            rh["ref_ret"] = pd.to_numeric(rh["hfq_close"], errors="coerce").pct_change()
            pw = work[["date", "hfq_close"]].copy()
            pw["pri_ret"] = pd.to_numeric(pw["hfq_close"], errors="coerce").pct_change()
            hm = pw[["date", "pri_ret"]].merge(rh[["date", "ref_ret"]], on="date", how="inner").dropna()
            if len(hm) >= 20:
                if len(hm) > 100:
                    idxs = np.linspace(0, len(hm) - 1, 100, dtype=int)
                    hm = hm.iloc[idxs]
                adiff = (hm["pri_ret"] - hm["ref_ret"]).abs()
                cross_check["hfq_ret_checked_days"] = int(len(hm))
                cross_check["max_hfq_ret_diff"] = round(float(adiff.max()), 6)
                cross_check["median_hfq_ret_diff"] = round(float(adiff.median()), 6)

        latest = work.iloc[-1]
        return {
            "passed": len(issues) == 0,
            "code": code,
            "rows": rows,
            "start_date": work["date"].min().strftime("%Y-%m-%d"),
            "end_date": work["date"].max().strftime("%Y-%m-%d"),
            "latest_raw_close": float(latest["raw_close"]),
            "latest_hfq_close": float(latest["hfq_close"]),
            "latest_nav": None if pd.isna(latest["nav"]) else float(latest["nav"]),
            "latest_premium_rate": None if pd.isna(latest["premium_rate"]) else float(latest["premium_rate"]),
            "max_abs_daily_ret": round(max_ret, 6),
            "ret_std": round(std_ret, 6),
            "nav_coverage": round(nav_cov, 4),
            "cross_check": cross_check,
            "issues": issues,
            "warnings": warnings,
        }
