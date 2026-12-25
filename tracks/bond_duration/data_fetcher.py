"""Track 4A (Bond ETF Duration Rotation) data fetcher & snapshot loader."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from core_platform.data_sources import DataIntegrityValidator, SnapshotManager, build_default_registry

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def freeze_snapshot(source_override: str | None = None) -> dict[str, Any]:
    cfg = load_config()
    src = build_default_registry().create(source_override or cfg["default_source"])
    mgr = SnapshotManager()
    data_by_code, meta_by_code, val_reports = {}, {}, {}

    for item in cfg["universe"]:
        code = item["code"]
        print(f"[4A Fetch] {code} ({item['name']}) ...")
        df = src.fetch_etf_history(code, cfg["data_range"]["start_date"], cfg["data_range"]["end_date"], include_nav=True)
        ref = src.fetch_reference_closes(code, count=10)
        rep = DataIntegrityValidator.validate_etf_df(
            df, code=code, min_rows=200,
            is_money_market=bool(item.get("is_money", False) or code == "511360.SH"),
            reference_closes=ref,
        )
        data_by_code[code] = df
        meta_by_code[code] = item
        val_reports[code] = rep
        print(f"   rows={rep['rows']} passed={rep['passed']} cross_diff={rep['cross_check'].get('max_rel_diff')}")

    return mgr.save_snapshot(cfg["snapshot_id"], data_by_code, meta_by_code, val_reports, src.source_name, cfg["data_range"]["start_date"], cfg["data_range"]["end_date"])


def load_aligned_panel(offline_only: bool = True) -> dict[str, Any]:
    cfg = load_config()
    mgr = SnapshotManager()
    data_by_code, manifest = mgr.load_snapshot(cfg["snapshot_id"], verify_hashes=True)
    if not offline_only:
        src = build_default_registry().create(cfg["default_source"])
        end_today = pd.Timestamp.now().strftime("%Y-%m-%d")
        data_by_code, _ = mgr.refresh_snapshot_tail_in_memory(
            data_by_code,
            lambda c, ldf: src.fetch_etf_history(c, (pd.Timestamp(ldf["date"].max()) - pd.Timedelta(days=60)).strftime("%Y-%m-%d"), end_today, include_nav=True),
        )
    dates = sorted(data_by_code[cfg["equity_ref_code"]]["date"].tolist())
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

    hfq_close = _mat("hfq_close")
    hfq_open = _mat("hfq_open")
    raw_open = _mat("raw_open")
    raw_close = _mat("raw_close")
    amount = _mat("amount").fillna(0.0)
    mask = np.zeros((len(traded), len(dates)), dtype=bool)
    for i, c in enumerate(traded):
        s_idx = int(hfq_close[c].notna().values.argmax()) if hfq_close[c].notna().any() else len(dates)
        mask[i, min(s_idx + 20, len(dates)) :] = True

    eq_s = data_by_code[cfg["equity_ref_code"]].set_index("date")["hfq_close"].reindex(dates).ffill()
    eq_close = eq_s.values.astype(np.float64)
    return {
        "cfg": cfg, "manifest": manifest, "dates": dates, "codes": traded,
        "names": {x["code"]: x["name"] for x in cfg["universe"]},
        "categories": {x["code"]: x["category"] for x in cfg["universe"]},
        "hfq_close": hfq_close, "hfq_open": hfq_open,
        "raw_open": raw_open, "raw_close": raw_close,
        "amount": amount, "tradable_mask": mask, "eq_hfq_close": eq_close,
    }
