"""Track 3 (A-Share Stocks) BaoStock single-session fetcher with raw+hfq+valuation+isST."""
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
    YahooFinanceDataSource,
)

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _to_bs_code(code: str) -> str:
    num, exch = code.split(".")
    return f"{exch.lower()}.{num}"


def _fetch_bs_table(bs_mod: Any, bs_code: str, start_d: str, end_d: str, adjustflag: str) -> pd.DataFrame:
    fields = "date,open,high,low,close,volume,amount,turn,peTTM,pbMRQ,isST"
    rs = bs_mod.query_history_k_data_plus(bs_code, fields, start_date=start_d, end_date=end_d, frequency="d", adjustflag=adjustflag)
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return pd.DataFrame(columns=rs.fields if hasattr(rs, "fields") else fields.split(","))
    df = pd.DataFrame(rows, columns=rs.fields)
    for col in ("open", "high", "low", "close", "volume", "amount", "turn", "peTTM", "pbMRQ", "isST"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _to_yf_code(code: str) -> str:
    num, exch = code.split(".")
    return f"{num}.{'SS' if exch == 'SH' else 'SZ'}"


def freeze_snapshot(source_override: str | None = None) -> dict[str, Any]:
    import baostock as bs

    cfg = load_config()
    start_d, end_d = cfg["data_range"]["start_date"], cfg["data_range"]["end_date"]
    mgr = SnapshotManager()
    yf_src = YahooFinanceDataSource(pause_sec=0.05)
    data_by_code, meta_by_code, val_reports = {}, {}, {}

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {lg.error_msg}")

    try:
        for idx, item in enumerate(cfg["universe"]):
            t0 = time.time()
            code = item["code"]
            bs_code = _to_bs_code(code)
            raw_df = _fetch_bs_table(bs, bs_code, start_d, end_d, adjustflag="3")
            if raw_df.empty:
                # Re-login once on transient BaoStock TCP socket drop
                try:
                    bs.logout()
                except Exception:
                    pass
                time.sleep(0.8)
                bs.login()
                raw_df = _fetch_bs_table(bs, bs_code, start_d, end_d, adjustflag="3")
            if raw_df.empty:
                raise RuntimeError(f"BaoStock returned empty data for {code}")

            # Fetch native BaoStock backAdjustFactor (0.08s/stock — exact 0.0 diff vs adjustflag="1"!)
            rs_af = bs.query_adjust_factor(code=bs_code, start_date="1990-01-01", end_date=end_d)
            af_rows = []
            while rs_af.error_code == "0" and rs_af.next():
                af_rows.append(rs_af.get_row_data())
            af_df = pd.DataFrame(af_rows, columns=rs_af.fields) if af_rows else pd.DataFrame(columns=["dividOperateDate", "backAdjustFactor"])

            m = raw_df.rename(columns={
                "open": "raw_open", "high": "raw_high", "low": "raw_low", "close": "raw_close",
            }).dropna(subset=["raw_close"]).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
            m["_dt"] = pd.to_datetime(m["date"])
            if not af_df.empty:
                af_df["_dt"] = pd.to_datetime(af_df["dividOperateDate"])
                af_df["backAdjustFactor"] = pd.to_numeric(af_df["backAdjustFactor"], errors="coerce")
                m = pd.merge_asof(m, af_df[["_dt", "backAdjustFactor"]].dropna().sort_values("_dt"), on="_dt", direction="backward")
                m["adj_factor"] = m["backAdjustFactor"].fillna(1.0)
                m.drop(columns=["backAdjustFactor"], inplace=True)
            else:
                m["adj_factor"] = 1.0
            m.drop(columns=["_dt"], inplace=True)

            for c in ("open", "high", "low", "close"):
                m[f"hfq_{c}"] = (m[f"raw_{c}"] * m["adj_factor"]).round(6)
            m.drop(columns=["adj_factor"], inplace=True)

            # Independent Yahoo Finance cross-check (recent raw_close + sampled full-history hfq returns)
            yf_df = yf_src.fetch_etf_history(_to_yf_code(code), start_d, end_d, include_nav=False)
            ref_closes = yf_df[["date", "raw_close"]].rename(columns={"raw_close": "close"}).tail(10)
            ref_hfq = yf_df[["date", "hfq_close"]].copy()
            m["raw_high"] = m[["raw_high", "raw_open", "raw_close", "raw_low"]].max(axis=1)
            m["raw_low"] = m[["raw_low", "raw_open", "raw_close", "raw_high"]].min(axis=1)
            m["hfq_high"] = m[["hfq_high", "hfq_open", "hfq_close", "hfq_low"]].max(axis=1)
            m["hfq_low"] = m[["hfq_low", "hfq_open", "hfq_close", "hfq_high"]].min(axis=1)
            m["volume"] = m["volume"].fillna(0.0)
            m["amount"] = m["amount"].fillna(0.0)
            m["volume_lots"] = (m["volume"] / 100.0).round(2)
            m["turn"] = m["turn"].ffill().fillna(0.0)
            m["peTTM"] = m["peTTM"].ffill()
            m["pbMRQ"] = m["pbMRQ"].ffill()
            m["isST"] = m["isST"].fillna(0.0)
            m["nav"] = np.nan
            m["ljjz"] = np.nan
            m["premium_rate"] = np.nan
            m["code"] = code

            rep = DataIntegrityValidator.validate_etf_df(
                m, code=code, min_rows=300, max_abs_daily_ret=0.35,
                board_limit_check=True, reference_closes=ref_closes,
                reference_hfq_df=ref_hfq, cross_check_source="yahoo",
            )
            data_by_code[code] = m
            meta_by_code[code] = item
            val_reports[code] = rep
            print(f"[3 Fetch {idx+1:2d}/{len(cfg['universe'])}] {code} ({item['name']}) rows={rep['rows']} passed={rep['passed']} xdiff={rep['cross_check'].get('max_rel_diff')} ({time.time()-t0:.1f}s)")
    finally:
        bs.logout()

    # Mirror benchmark & cash harbor ETFs from verified SHA256 snapshot etf_global_macro_v1
    src_data, src_manifest = mgr.load_snapshot("etf_global_macro_v1", verify_hashes=True)
    for code, name, is_money in ((cfg["benchmark_code"], "沪深300ETF", False), (cfg["harbor_cash_code"], "银华日利ETF", True)):
        df = src_data[code].copy()
        df = df[(df["date"] >= start_d) & (df["date"] <= end_d)].reset_index(drop=True)
        rep = DataIntegrityValidator.validate_etf_df(df, code=code, min_rows=500, is_money_market=is_money)
        rep["cross_check"] = src_manifest["symbols"][code]["validation"].get("cross_check", {})
        data_by_code[code] = df
        meta_by_code[code] = {"code": code, "name": name, "industry": "基准参考", "verified_from_snapshot": "etf_global_macro_v1"}
        val_reports[code] = rep

    return mgr.save_snapshot(cfg["snapshot_id"], data_by_code, meta_by_code, val_reports, "baostock+yahoo_adj_crosscheck", start_d, end_d)


def load_aligned_panel(offline_only: bool = True) -> dict[str, Any]:
    cfg = load_config()
    data_by_code, manifest = SnapshotManager().load_snapshot(cfg["snapshot_id"], verify_hashes=True)
    dates = sorted(data_by_code[cfg["benchmark_code"]]["date"].tolist())
    codes = [x["code"] for x in cfg["universe"]]
    n, t_len = len(codes), len(dates)

    def _mat(col: str, fill_val: float | None = None) -> np.ndarray:
        def _col_s(c: str) -> pd.Series:
            if col not in data_by_code[c].columns:
                return pd.Series(np.nan, index=dates)
            s = data_by_code[c].set_index("date")[col].reindex(dates)
            fv = s.first_valid_index()
            if fv is not None:
                s.loc[fv:] = s.loc[fv:].ffill()
            return s
        df = pd.DataFrame({c: _col_s(c) for c in codes}, index=dates)
        if fill_val is not None:
            df = df.fillna(fill_val)
        return df.values.T.astype(np.float64)

    hfq_close = _mat("hfq_close")
    hfq_open = _mat("hfq_open")
    hfq_high = _mat("hfq_high")
    hfq_low = _mat("hfq_low")
    raw_close = _mat("raw_close")
    raw_open = _mat("raw_open")
    vol_lots = _mat("volume_lots", 0.0)
    amount = _mat("amount", 0.0)
    turn = _mat("turn", 0.0)
    pe = _mat("peTTM", 0.0)
    pb = _mat("pbMRQ", 0.0)
    is_st = _mat("isST", 0.0)

    # Strict causal tradable mask: listed >= 40 days, not ST, volume > 0, trailing 20D avg amount >= 50M
    mask = np.zeros((n, t_len), dtype=bool)
    min_amt = float(cfg["rules"]["min_avg_amount"])
    for i in range(n):
        listed = np.isfinite(raw_close[i])
        if not listed.any():
            continue
        first_i = int(listed.argmax())
        avg_amt = pd.Series(amount[i]).rolling(20, min_periods=5).mean().fillna(0.0).values
        ok = listed & (is_st[i] < 0.5) & (vol_lots[i] > 0) & (avg_amt >= min_amt)
        ok[: min(first_i + 40, t_len)] = False
        mask[i] = ok

    bm_df = data_by_code[cfg["benchmark_code"]].set_index("date").reindex(dates).ffill().bfill()
    cash_df = data_by_code[cfg["harbor_cash_code"]].set_index("date").reindex(dates).ffill().bfill()

    return {
        "cfg": cfg, "manifest": manifest, "dates": dates, "codes": codes,
        "names": {x["code"]: x["name"] for x in cfg["universe"]},
        "industries": {x["code"]: x["industry"] for x in cfg["universe"]},
        "hfq_close": np.nan_to_num(hfq_close, nan=0.0), "hfq_open": np.nan_to_num(hfq_open, nan=0.0),
        "hfq_high": np.nan_to_num(hfq_high, nan=0.0), "hfq_low": np.nan_to_num(hfq_low, nan=0.0),
        "raw_close": np.nan_to_num(raw_close, nan=0.0), "raw_open": np.nan_to_num(raw_open, nan=0.0),
        "volume_lots": vol_lots, "amount": amount, "turn": turn, "pe": pe, "pb": pb, "is_st": is_st,
        "tradable_mask": mask,
        "bm_hfq_close": bm_df["hfq_close"].values.astype(np.float64),
        "bm_hfq_open": bm_df["hfq_open"].values.astype(np.float64),
        "cash_hfq_close": cash_df["hfq_close"].values.astype(np.float64),
        "cash_raw_close": cash_df["raw_close"].values.astype(np.float64),
    }
