"""Track 5A (US/Overseas ETFs) Yahoo Finance data fetcher & snapshot loader."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from core_platform.data_sources import DataIntegrityValidator, SnapshotManager, YahooFinanceDataSource

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def freeze_snapshot(source_override: str | None = None) -> dict[str, Any]:
    cfg = load_config()
    src = YahooFinanceDataSource()
    mgr = SnapshotManager()
    start_d, end_d = cfg["data_range"]["start_date"], cfg["data_range"]["end_date"]
    data_by_code, meta_by_code, val_reports = {}, {}, {}

    for item in cfg["universe"]:
        code = item["code"]
        print(f"[5A Fetch ETF] {code} ({item['name']}) ...")
        df = src.fetch_etf_history(code, start_d, end_d, include_nav=False)
        ref = src.fetch_reference_closes(code, count=8)
        rep = DataIntegrityValidator.validate_etf_df(
            df, code=code, min_rows=500, is_money_market=(code == "SHY"),
            max_abs_daily_ret=0.45, reference_closes=ref,
        )
        data_by_code[code] = df
        meta_by_code[code] = item
        val_reports[code] = rep
        print(f"   rows={rep['rows']} passed={rep['passed']} cross_diff={rep['cross_check'].get('max_rel_diff')}")

    for item in cfg["macro_universe"]:
        code = item["code"]
        print(f"[5A Fetch Macro] {code} ({item['name']}) ...")
        df = src.fetch_etf_history(code, start_d, end_d, include_nav=False)
        rep = DataIntegrityValidator.validate_etf_df(df, code=code, min_rows=500, is_macro_ref=True)
        data_by_code[code] = df
        meta_by_code[code] = item
        val_reports[code] = rep
        print(f"   rows={rep['rows']} passed={rep['passed']} issues={rep['issues']}")

    return mgr.save_snapshot(cfg["snapshot_id"], data_by_code, meta_by_code, val_reports, "yahoo", start_d, end_d)


def load_aligned_panel(offline_only: bool = True) -> dict[str, Any]:
    cfg = load_config()
    mgr = SnapshotManager()
    data_by_code, manifest = mgr.load_snapshot(cfg["snapshot_id"], verify_hashes=True)
    if not offline_only:
        src = YahooFinanceDataSource()
        end_today = pd.Timestamp.now().strftime("%Y-%m-%d")
        data_by_code, _ = mgr.refresh_snapshot_tail_in_memory(
            data_by_code,
            lambda c, ldf: src.fetch_etf_history(c, (pd.Timestamp(ldf["date"].max()) - pd.Timedelta(days=60)).strftime("%Y-%m-%d"), end_today, include_nav=False),
        )
    dates = sorted(data_by_code[cfg["benchmark_code"]]["date"].tolist())
    traded = cfg["traded_codes"]

    def _mat(col: str) -> pd.DataFrame:
        out = {}
        for c in traded:
            s = data_by_code[c].set_index("date")[col].reindex(dates)
            fv = s.first_valid_index()
            if fv is not None:
                s.loc[fv:] = s.loc[fv:].ffill()
            out[c] = s
        return pd.DataFrame(out, index=dates)

    def _macro(code: str) -> np.ndarray:
        s = data_by_code[code].set_index("date")["raw_close"].reindex(dates)
        fv = s.first_valid_index()
        if fv is not None:
            s.loc[fv:] = s.loc[fv:].ffill()
        return s.values.astype(np.float64)

    mask = np.ones((len(traded), len(dates)), dtype=bool)
    mask[:, :15] = False
    for i, c in enumerate(traded):
        mask[i] &= _mat("hfq_close")[c].notna().values
    return {
        "cfg": cfg, "manifest": manifest, "dates": dates, "codes": traded,
        "names": {x["code"]: x["name"] for x in cfg["universe"]},
        "categories": {x["code"]: x["category"] for x in cfg["universe"]},
        "hfq_close": _mat("hfq_close"), "hfq_open": _mat("hfq_open"),
        "raw_close": _mat("raw_close"), "raw_open": _mat("raw_open"),
        "amount": _mat("amount").fillna(0.0), "tradable_mask": mask,
        "vix": _macro("^VIX"), "tnx": _macro("^TNX"), "irx": _macro("^IRX"),
    }
