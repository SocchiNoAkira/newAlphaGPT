"""Track 4C (Off-Exchange Mutual Funds) EastMoney real NAV fetcher & snapshot loader."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from core_platform.data_sources import DataIntegrityValidator, SnapshotManager, TencentEastMoneyDataSource

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def freeze_snapshot(source_override: str | None = None) -> dict[str, Any]:
    cfg = load_config()
    src = TencentEastMoneyDataSource()
    mgr = SnapshotManager()
    start_d, end_d = cfg["data_range"]["start_date"], cfg["data_range"]["end_date"]
    data_by_code, meta_by_code, val_reports = {}, {}, {}

    for item in cfg["universe"]:
        code = item["code"]
        f6 = item["fund_code"]
        print(f"[4C Fetch] {f6} ({item['name']}) ...")
        df = src.fetch_mutual_fund_history(f6, start_d, end_d)
        rep = DataIntegrityValidator.validate_etf_df(df, code=code, min_rows=500, max_abs_daily_ret=0.25)
        data_by_code[code] = df
        meta_by_code[code] = item
        val_reports[code] = rep
        print(f"   rows={rep['rows']} passed={rep['passed']} latest={rep['end_date']} DWJZ={rep['latest_raw_close']}")

    return mgr.save_snapshot(cfg["snapshot_id"], data_by_code, meta_by_code, val_reports, "eastmoney_lsjz", start_d, end_d)


def load_aligned_panel(offline_only: bool = True) -> dict[str, Any]:
    cfg = load_config()
    mgr = SnapshotManager()
    data_by_code, manifest = mgr.load_snapshot(cfg["snapshot_id"], verify_hashes=True)
    if not offline_only:
        src = TencentEastMoneyDataSource()
        end_today = pd.Timestamp.now().strftime("%Y-%m-%d")
        f_map = {x["code"]: x["fund_code"] for x in cfg["universe"]}
        data_by_code, _ = mgr.refresh_snapshot_tail_in_memory(
            data_by_code,
            lambda c, ldf: src.fetch_mutual_fund_history(f_map[c], (pd.Timestamp(ldf["date"].max()) - pd.Timedelta(days=60)).strftime("%Y-%m-%d"), end_today),
        )
    dates = sorted(data_by_code[cfg["equity_ref_code"]]["date"].tolist())
    codes = [x["code"] for x in cfg["universe"]]
    n, t_len = len(codes), len(dates)

    def _mat(col: str) -> pd.DataFrame:
        out = {}
        for c in codes:
            s = data_by_code[c].set_index("date")[col].reindex(dates)
            fv = s.first_valid_index()
            if fv is not None:
                s.loc[fv:] = s.loc[fv:].ffill()
            out[c] = s
        return pd.DataFrame(out, index=dates)

    hfq_close = _mat("hfq_close")
    raw_close = _mat("raw_close")
    mask = np.zeros((n, t_len), dtype=bool)
    can_buy = np.ones((n, t_len), dtype=bool)
    buy_limited = np.zeros((n, t_len), dtype=bool)
    can_sell = np.ones((n, t_len), dtype=bool)
    sgzt_latest: dict[str, str] = {}
    for i, c in enumerate(codes):
        valid_vals = hfq_close[c].notna().values
        if valid_vals.any():
            first = int(valid_vals.argmax())
            mask[i, min(first + 30, t_len) :] = True
        df_c = data_by_code[c].set_index("date").reindex(dates)
        if "sgzt" in df_c.columns:
            s_sg = df_c["sgzt"].ffill().fillna("开放申购").astype(str)
            can_buy[i] = ~s_sg.str.contains("暂停申购|封闭期", na=False).values
            buy_limited[i] = s_sg.str.contains("限制大额", na=False).values
            sgzt_latest[c] = str(s_sg.iloc[-1])
        else:
            sgzt_latest[c] = "开放申购"
        if "shzt" in df_c.columns:
            s_sh = df_c["shzt"].ffill().fillna("开放赎回").astype(str)
            can_sell[i] = ~s_sh.str.contains("暂停赎回", na=False).values

    return {
        "cfg": cfg, "manifest": manifest, "dates": dates, "codes": codes,
        "names": {x["code"]: x["name"] for x in cfg["universe"]},
        "categories": {x["code"]: x["category"] for x in cfg["universe"]},
        "share_class": {x["code"]: x.get("share_class", "C") for x in cfg["universe"]},
        "buy_fee_by_code": {x["code"]: float(x.get("buy_fee_rate", cfg["rules"]["buy_fee_rate"])) for x in cfg["universe"]},
        "sell_fee_lt_1y_by_code": {x["code"]: float(x.get("sell_fee_lt_1y", 0.0)) for x in cfg["universe"]},
        "hfq_close": hfq_close, "raw_close": raw_close,
        "tradable_mask": mask, "can_buy": can_buy, "buy_limited": buy_limited,
        "can_sell": can_sell, "sgzt_latest": sgzt_latest,
    }
