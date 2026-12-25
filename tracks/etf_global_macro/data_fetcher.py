"""Dedicated real-data fetcher & offline snapshot freezer for Track 1A (etf_global_macro)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from core_platform.data_sources import (
    DataIntegrityValidator,
    SnapshotManager,
    build_default_registry,
)

CFG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict[str, Any]:
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def freeze_snapshot(source_override: str | None = None) -> dict[str, Any]:
    cfg = load_config()
    src_name = source_override or cfg.get("default_source", "tencent_em")
    reg = build_default_registry()
    source = reg.create(src_name)
    start_date = cfg["data_range"]["start_date"]
    end_date = cfg["data_range"]["end_date"]

    data_by_code: dict[str, pd.DataFrame] = {}
    meta_by_code: dict[str, dict[str, Any]] = {}
    reports: dict[str, dict[str, Any]] = {}

    for item in cfg["universe"]:
        code = item["code"]
        name = item["name"]
        is_money = bool(item.get("is_money", False))
        print(f"[1A Fetch] {code} ({name}) via {src_name} ...")
        df = source.fetch_etf_history(code, start_date, end_date, include_nav=True)
        ref = source.fetch_reference_closes(code, count=10)
        rep = DataIntegrityValidator.validate_etf_df(
            df, code=code, min_rows=100, max_abs_daily_ret=0.30,
            is_money_market=is_money, reference_closes=ref, cross_check_tol=0.015,
        )
        print(
            f"   rows={rep['rows']} | {rep.get('start_date')}..{rep.get('end_date')} "
            f"| close={rep.get('latest_raw_close')} | prem={rep.get('latest_premium_rate')} "
            f"| cross_diff={rep['cross_check'].get('max_rel_diff')} | passed={rep['passed']}"
        )
        if rep["issues"]:
            print(f"   ISSUES: {rep['issues']}")
        if rep["warnings"]:
            print(f"   WARNINGS: {rep['warnings']}")
        data_by_code[code] = df
        meta_by_code[code] = item
        reports[code] = rep
        time.sleep(0.2)

    mgr = SnapshotManager()
    manifest = mgr.save_snapshot(
        snapshot_id=cfg["snapshot_id"],
        data_by_code=data_by_code,
        metadata_by_code=meta_by_code,
        validation_reports=reports,
        source_name=src_name,
        start_date=start_date,
        end_date=end_date,
    )
    if not manifest["integrity_passed"]:
        raise RuntimeError(f"Track 1A snapshot failed integrity validation! Check {cfg['snapshot_id']}/manifest.json")
    return manifest


def load_aligned_panel(offline_only: bool = True) -> dict[str, Any]:
    """Load frozen snapshot into aligned [N, T] numpy/DataFrame matrices (strictly no zero-fill on pre-IPO!)."""
    cfg = load_config()
    mgr = SnapshotManager()
    data_by_code, manifest = mgr.load_snapshot(cfg["snapshot_id"], verify_hashes=True)
    if not offline_only:
        src = build_default_registry().create(cfg.get("default_source", "tencent_em"))
        end_today = pd.Timestamp.now().strftime("%Y-%m-%d")
        data_by_code, _ = mgr.refresh_snapshot_tail_in_memory(
            data_by_code,
            lambda c, ldf: src.fetch_etf_history(c, (pd.Timestamp(ldf["date"].max()) - pd.Timedelta(days=60)).strftime("%Y-%m-%d"), end_today, include_nav=True),
        )

    codes = [item["code"] for item in cfg["universe"]]
    names = {item["code"]: item["name"] for item in cfg["universe"]}
    categories = {item["code"]: item["category"] for item in cfg["universe"]}
    is_qdii = {item["code"]: bool(item.get("is_qdii", False)) for item in cfg["universe"]}
    max_prem = {item["code"]: item.get("max_premium") for item in cfg["universe"]}

    # Master trading calendar from CSI300 ETF (510300.SH)
    master_dates = sorted(data_by_code["510300.SH"]["date"].unique().tolist())

    def pivot_col(col: str, ffill_after_ipo: bool = True) -> pd.DataFrame:
        series_dict = {}
        for c in codes:
            s = data_by_code[c].set_index("date")[col].reindex(master_dates)
            if ffill_after_ipo:
                first_valid = s.first_valid_index()
                if first_valid is not None:
                    s.loc[first_valid:] = s.loc[first_valid:].ffill()
            series_dict[c] = s.astype(float)
        return pd.DataFrame(series_dict, index=master_dates)

    raw_open = pivot_col("raw_open")
    raw_high = pivot_col("raw_high")
    raw_low = pivot_col("raw_low")
    raw_close = pivot_col("raw_close")
    hfq_open = pivot_col("hfq_open")
    hfq_high = pivot_col("hfq_high")
    hfq_low = pivot_col("hfq_low")
    hfq_close = pivot_col("hfq_close")
    amount = pivot_col("amount", ffill_after_ipo=False).fillna(0.0)
    premium_rate = pivot_col("premium_rate", ffill_after_ipo=True).fillna(0.0)

    # Strict tradable mask: ETF must actually have real listing data (after 60-day warmup)
    has_data = raw_close.notna() & (raw_close > 0)
    tradable_np = np.zeros((len(codes), len(master_dates)), dtype=bool)
    for i, c in enumerate(codes):
        valid_idx = np.where(has_data[c].values)[0]
        if len(valid_idx) > 65:
            tradable_np[i, valid_idx[0] + 60 :] = True

    return {
        "cfg": cfg,
        "manifest": manifest,
        "dates": master_dates,
        "codes": codes,
        "names": names,
        "categories": categories,
        "is_qdii": is_qdii,
        "max_prem": max_prem,
        "raw_open": raw_open,
        "raw_high": raw_high,
        "raw_low": raw_low,
        "raw_close": raw_close,
        "hfq_open": hfq_open,
        "hfq_high": hfq_high,
        "hfq_low": hfq_low,
        "hfq_close": hfq_close,
        "amount": amount,
        "premium_rate": premium_rate,
        "tradable_mask": tradable_np,
    }
