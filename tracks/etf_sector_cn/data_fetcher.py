"""Dedicated real-data fetcher & offline snapshot freezer for Track 1B (etf_sector_cn)."""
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
    source = build_default_registry().create(src_name)
    start_date = cfg["data_range"]["start_date"]
    end_date = cfg["data_range"]["end_date"]

    data_by_code: dict[str, pd.DataFrame] = {}
    meta_by_code: dict[str, dict[str, Any]] = {}
    reports: dict[str, dict[str, Any]] = {}

    for item in cfg["universe"]:
        code = item["code"]
        name = item["name"]
        is_money = bool(item.get("is_money", False))
        print(f"[1B Fetch] {code} ({name}) via {src_name} ...")
        # Reuse existing verified 510300 / 511880 if already fetched in 1A snapshot? Keep standalone clean fetch!
        df = source.fetch_etf_history(code, start_date, end_date, include_nav=False)
        ref = source.fetch_reference_closes(code, count=10)
        rep = DataIntegrityValidator.validate_etf_df(
            df, code=code, min_rows=80, max_abs_daily_ret=0.30,
            is_money_market=is_money, reference_closes=ref, cross_check_tol=0.015,
        )
        print(
            f"   rows={rep['rows']} | {rep.get('start_date')}..{rep.get('end_date')} "
            f"| close={rep.get('latest_raw_close')} | cross_diff={rep['cross_check'].get('max_rel_diff')} | passed={rep['passed']}"
        )
        if rep["issues"]:
            print(f"   ISSUES: {rep['issues']}")
        data_by_code[code] = df
        meta_by_code[code] = item
        reports[code] = rep
        time.sleep(0.15)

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
        raise RuntimeError(f"Track 1B snapshot failed integrity validation! Check {cfg['snapshot_id']}/manifest.json")
    return manifest


def load_aligned_panel(offline_only: bool = True) -> dict[str, Any]:
    cfg = load_config()
    mgr = SnapshotManager()
    data_by_code, manifest = mgr.load_snapshot(cfg["snapshot_id"], verify_hashes=True)
    if not offline_only:
        src = build_default_registry().create(cfg.get("default_source", "tencent_em"))
        end_today = pd.Timestamp.now().strftime("%Y-%m-%d")
        data_by_code, _ = mgr.refresh_snapshot_tail_in_memory(
            data_by_code,
            lambda c, ldf: src.fetch_etf_history(c, (pd.Timestamp(ldf["date"].max()) - pd.Timedelta(days=60)).strftime("%Y-%m-%d"), end_today, include_nav=False),
        )

    codes = [item["code"] for item in cfg["universe"]]
    names = {item["code"]: item["name"] for item in cfg["universe"]}
    categories = {item["code"]: item["category"] for item in cfg["universe"]}
    master_dates = sorted(data_by_code[cfg["benchmark_code"]]["date"].unique().tolist())

    def pivot_col(col: str, ffill_after_ipo: bool = True) -> pd.DataFrame:
        series_dict = {}
        for c in codes:
            s = data_by_code[c].set_index("date")[col].reindex(master_dates)
            if ffill_after_ipo:
                fv = s.first_valid_index()
                if fv is not None:
                    s.loc[fv:] = s.loc[fv:].ffill()
            series_dict[c] = s.astype(float)
        return pd.DataFrame(series_dict, index=master_dates)

    raw_open = pivot_col("raw_open")
    raw_close = pivot_col("raw_close")
    hfq_open = pivot_col("hfq_open")
    hfq_high = pivot_col("hfq_high")
    hfq_low = pivot_col("hfq_low")
    hfq_close = pivot_col("hfq_close")
    amount = pivot_col("amount", ffill_after_ipo=False).fillna(0.0)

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
        "raw_open": raw_open,
        "raw_close": raw_close,
        "hfq_open": hfq_open,
        "hfq_high": hfq_high,
        "hfq_low": hfq_low,
        "hfq_close": hfq_close,
        "amount": amount,
        "tradable_mask": tradable_np,
    }
