"""Track 2 data fetcher & strict US-to-CN timezone lag aligner (ZERO future peek!)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from core_platform.data_sources import (
    DataIntegrityValidator,
    SnapshotManager,
    TencentEastMoneyDataSource,
    YahooFinanceDataSource,
    build_default_registry,
)

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def align_us_to_cn_strict_causal(
    us_df: pd.DataFrame,
    cn_dates: list[str],
    value_col: str = "raw_close",
) -> pd.Series:
    """Strictly causal US-to-CN alignment.

    At CN market close on date `d` (15:00 CST), the US session dated `d` has NOT started/closed yet.
    Therefore we ONLY allow US bars with `us_date < d` (strictly earlier date!).
    """
    us_clean = us_df[["date", value_col]].copy()
    us_clean["date"] = pd.to_datetime(us_clean["date"])
    us_clean[value_col] = pd.to_numeric(us_clean[value_col], errors="coerce")
    us_clean = us_clean.dropna().sort_values("date").reset_index(drop=True)

    cn_dt = pd.DataFrame({"cn_date": pd.to_datetime(cn_dates)})
    # allow_exact_matches=False strictly enforces us_date < cn_date!
    merged = pd.merge_asof(
        cn_dt.sort_values("cn_date"),
        us_clean.rename(columns={"date": "us_date"}),
        left_on="cn_date",
        right_on="us_date",
        direction="backward",
        allow_exact_matches=False,
    )
    out = pd.Series(merged[value_col].values, index=cn_dates, dtype=np.float64)
    return out


def freeze_snapshot(source_override: str | None = None) -> dict[str, Any]:
    cfg = load_config()
    start_d = cfg["data_range"]["start_date"]
    end_d = cfg["data_range"]["end_date"]
    reg = build_default_registry()
    cn_src = reg.create(source_override or cfg["default_source"]) if source_override else TencentEastMoneyDataSource()
    yf_src = YahooFinanceDataSource()
    mgr = SnapshotManager()

    data_by_code: dict[str, pd.DataFrame] = {}
    meta_by_code: dict[str, dict[str, Any]] = {}
    val_reports: dict[str, dict[str, Any]] = {}

    # 1) Domestic ETFs + Sina cross-check
    for item in cfg["domestic_universe"]:
        code = item["code"]
        print(f"[2 Fetch CN] {code} ({item['name']}) ...")
        df = cn_src.fetch_etf_history(code, start_d, end_d, include_nav=True)
        ref = cn_src.fetch_reference_closes(code, count=10)
        rep = DataIntegrityValidator.validate_etf_df(
            df, code=code, min_rows=500, is_money_market=bool(item.get("is_money", False)), reference_closes=ref
        )
        data_by_code[code] = df
        meta_by_code[code] = {**item, "source": cn_src.source_name}
        val_reports[code] = rep
        print(f"   rows={rep['rows']} passed={rep['passed']} cross_diff={rep['cross_check'].get('max_rel_diff')}")

    # 2) Overseas Macro via Yahoo Finance (trust_env=True)
    for item in cfg["macro_universe"]:
        code = item["code"]
        print(f"[2 Fetch US/Macro] {code} ({item['name']}) ...")
        df = yf_src.fetch_etf_history(code, start_d, end_d, include_nav=False)
        rep = DataIntegrityValidator.validate_etf_df(
            df, code=code, min_rows=500, is_macro_ref=bool(item.get("is_macro_ref", True)), max_abs_daily_ret=0.45
        )
        data_by_code[code] = df
        meta_by_code[code] = {**item, "source": yf_src.source_name}
        val_reports[code] = rep
        print(f"   rows={rep['rows']} passed={rep['passed']} issues={rep['issues']}")

    manifest = mgr.save_snapshot(
        snapshot_id=cfg["snapshot_id"],
        data_by_code=data_by_code,
        metadata_by_code=meta_by_code,
        validation_reports=val_reports,
        source_name=f"{cn_src.source_name}+{yf_src.source_name}",
        start_date=start_d,
        end_date=end_d,
    )
    return manifest


def load_aligned_panel(offline_only: bool = True) -> dict[str, Any]:
    cfg = load_config()
    mgr = SnapshotManager()
    data_by_code, manifest = mgr.load_snapshot(cfg["snapshot_id"], verify_hashes=True)
    if not offline_only:
        cn_src = TencentEastMoneyDataSource()
        yf_src = YahooFinanceDataSource()
        end_today = pd.Timestamp.now().strftime("%Y-%m-%d")
        cn_codes = {x["code"] for x in cfg["domestic_universe"]}
        data_by_code, _ = mgr.refresh_snapshot_tail_in_memory(
            data_by_code,
            lambda c, ldf: (
                cn_src.fetch_etf_history(c, (pd.Timestamp(ldf["date"].max()) - pd.Timedelta(days=60)).strftime("%Y-%m-%d"), end_today, include_nav=True)
                if c in cn_codes
                else yf_src.fetch_etf_history(c, (pd.Timestamp(ldf["date"].max()) - pd.Timedelta(days=60)).strftime("%Y-%m-%d"), end_today, include_nav=False)
            ),
        )

    primary = cfg["primary_code"]
    eq_ref = cfg["equity_ref_code"]
    cash_code = cfg["harbor_cash_code"]

    cn_dates = sorted(data_by_code[primary]["date"].tolist())

    def _align_cn(code: str, col: str) -> np.ndarray:
        s = data_by_code[code].set_index("date")[col].reindex(cn_dates)
        fv = s.first_valid_index()
        if fv is not None:
            s.loc[fv:] = s.loc[fv:].ffill()
        return s.values.astype(np.float64)

    panel = {
        "cfg": cfg,
        "manifest": manifest,
        "dates": cn_dates,
        "gold_raw_open": _align_cn(primary, "raw_open"),
        "gold_raw_close": _align_cn(primary, "raw_close"),
        "gold_hfq_open": _align_cn(primary, "hfq_open"),
        "gold_hfq_close": _align_cn(primary, "hfq_close"),
        "gold_hfq_high": _align_cn(primary, "hfq_high"),
        "gold_hfq_low": _align_cn(primary, "hfq_low"),
        "gold_amount": _align_cn(primary, "amount"),
        "eq_hfq_close": _align_cn(eq_ref, "hfq_close"),
        "bond_hfq_close": _align_cn(cfg["bond_ref_code"], "hfq_close"),
        "cash_raw_close": _align_cn(cash_code, "raw_close"),
        "cash_hfq_close": _align_cn(cash_code, "hfq_close"),
        # Strictly lagged US macro series (us_date < cn_date!)
        "us_gc": align_us_to_cn_strict_causal(data_by_code["GC=F"], cn_dates, "raw_close").values,
        "us_dxy": align_us_to_cn_strict_causal(data_by_code["DX-Y.NYB"], cn_dates, "raw_close").values,
        "us_tnx": align_us_to_cn_strict_causal(data_by_code["^TNX"], cn_dates, "raw_close").values,
        "us_cny": align_us_to_cn_strict_causal(data_by_code["CNY=X"], cn_dates, "raw_close").values,
        # Keep raw macro DataFrames too for strict timezone lag unit audits
        "raw_macro_dfs": {k: data_by_code[k] for k in ("GC=F", "DX-Y.NYB", "^TNX", "CNY=X")},
    }
    return panel
