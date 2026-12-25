"""Track 4B (Convertible Bonds) real CB + underlying stock + live JSL redeem fetcher."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml

from core_platform.data_sources import (
    STANDARD_COLUMNS,
    DataIntegrityValidator,
    SnapshotManager,
    YahooFinanceDataSource,
    normalize_code,
)

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def _to_sina_sym(code: str) -> str:
    num, exch = normalize_code(code).split(".")
    return f"{'sh' if exch == 'SH' else 'sz'}{num}"


def _to_yf_sym(code: str) -> str:
    num, exch = normalize_code(code).split(".")
    return f"{num}.{'SS' if exch == 'SH' else 'SZ'}"


def _fetch_sina_kline(sess: requests.Session, code: str, start_d: str, end_d: str, datalen: int = 2000) -> pd.DataFrame:
    sym = _to_sina_sym(code)
    r = sess.get(
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData",
        params={"symbol": sym, "scale": "240", "ma": "no", "datalen": str(datalen)},
        timeout=15,
    )
    r.raise_for_status()
    rows = r.json()
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"Sina returned empty kline for {code}")
    parsed = []
    for item in rows:
        try:
            d = str(item["day"])[:10]
            if d < start_d or d > end_d:
                continue
            o, h, l, c, v = float(item["open"]), float(item["high"]), float(item["low"]), float(item["close"]), float(item.get("volume", 0.0))
            if c <= 0 or o <= 0:
                continue
            h = max(h, o, c, l)
            l = min(l, o, c, h)
            parsed.append({
                "date": d, "code": code,
                "raw_open": o, "raw_high": h, "raw_low": l, "raw_close": c,
                "hfq_open": o, "hfq_high": h, "hfq_low": l, "hfq_close": c,
                "volume_lots": round(v / 100.0, 2), "amount": round(v * c, 2),
                "nav": np.nan, "ljjz": np.nan, "premium_rate": np.nan,
            })
        except Exception:
            continue
    if not parsed:
        raise RuntimeError(f"Sina returned no in-range bars for {code}")
    return pd.DataFrame(parsed)[STANDARD_COLUMNS].drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def load_config() -> dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _parse_redeem_hits(text: Any) -> int:
    s = str(text or "")
    m = re.search(r"(\d+)\s*/\s*15", s)
    return int(m.group(1)) if m else 0


def _rating_ok(rating: str) -> bool:
    r = str(rating or "").strip().upper()
    if not r or r in ("NAN", "NONE"):
        return True
    bad = ("C", "CC", "CCC", "B-", "B", "B+", "BB-", "BB", "BB+", "BBB-", "BBB", "BBB+", "A-")
    return r not in bad


def _fetch_em_cb_catalog() -> dict[str, dict[str, Any]]:
    sess = requests.Session()
    sess.trust_env = False
    sess.headers.update({"User-Agent": "Mozilla/5.0"})
    catalog: dict[str, dict[str, Any]] = {}
    for page in range(1, 5):
        r = sess.get("https://datacenter-web.eastmoney.com/api/data/v1/get", params={
            "sortColumns": "LISTING_DATE", "sortTypes": "-1", "pageSize": 300, "pageNumber": page,
            "reportName": "RPT_BOND_CB_LIST", "columns": "ALL",
        }, timeout=15)
        rows = ((r.json() or {}).get("result") or {}).get("data") or []
        if not rows:
            break
        for row in rows:
            c6 = str(row.get("SECURITY_CODE", "")).strip()
            if not c6 or not c6.startswith(("110", "111", "113", "118", "123", "127", "128")):
                continue
            catalog[c6] = {
                "code": normalize_code(c6),
                "name": str(row.get("SECURITY_NAME_ABBR", c6)),
                "stock_code": normalize_code(str(row.get("CONVERT_STOCK_CODE", "")).strip()),
                "list_date": str(row.get("LISTING_DATE") or "")[:10],
                "delist_date": str(row.get("DELIST_DATE") or "")[:10],
                "expire_date": str(row.get("EXPIRE_DATE") or "")[:10],
                "transfer_start": str(row.get("TRANSFER_START_DATE") or "")[:10],
                "init_conv_px": float(row["INITIAL_TRANSFER_PRICE"]) if row.get("INITIAL_TRANSFER_PRICE") else np.nan,
                "rating": str(row.get("RATING") or ""),
                "issue_scale": float(row["ACTUAL_ISSUE_SCALE"]) if row.get("ACTUAL_ISSUE_SCALE") else 5.0,
            }
        time.sleep(0.15)
    return catalog


def freeze_snapshot(source_override: str | None = None) -> dict[str, Any]:
    import akshare as ak

    cfg = load_config()
    start_d, end_d = cfg["data_range"]["start_date"], cfg["data_range"]["end_date"]
    sina_sess = requests.Session()
    sina_sess.trust_env = False
    sina_sess.headers.update({"User-Agent": "Mozilla/5.0"})
    yf_src = YahooFinanceDataSource(pause_sec=0.05)
    mgr = SnapshotManager()

    print("[4B Fetch] Loading EastMoney CB catalog & live JSL forced-redemption table ...")
    em_cat = _fetch_em_cb_catalog()
    jsl_df = ak.bond_cb_redeem_jsl()
    jsl_map: dict[str, dict[str, Any]] = {}
    for _, row in jsl_df.iterrows():
        c6 = str(row["代码"]).strip()
        jsl_map[c6] = {
            "live_price": float(row["现价"]) if pd.notna(row["现价"]) else np.nan,
            "stock_code": normalize_code(str(row["正股代码"]).strip()),
            "rem_scale": float(row["剩余规模"]) if pd.notna(row["剩余规模"]) else np.nan,
            "live_conv_px": float(row["转股价"]) if pd.notna(row["转股价"]) else np.nan,
            "redeem_status": str(row.get("强赎状态") or "").strip(),
            "redeem_hits_live": _parse_redeem_hits(row.get("强赎天计数")),
            "last_trade_date": str(row.get("最后交易日") or "")[:10],
            "expire_date": str(row.get("到期日") or "")[:10],
            "list_conv_date": str(row.get("转股起始日") or "")[:10],
        }

    # Select curated real pool:
    # 1) Active CBs with early listing date (so long history!) + force-include active redemption warning cases
    target_active = int(cfg["pool_config"]["target_active_count"])
    target_delisted = int(cfg["pool_config"]["target_delisted_count"])

    priority_redeem = [c for c, j in jsl_map.items() if (j["redeem_status"] == "已公告强赎" or j["redeem_hits_live"] >= 8) and c in em_cat]
    early_active = sorted(
        [c for c in jsl_map if c in em_cat and c not in priority_redeem and em_cat[c]["list_date"] and em_cat[c]["list_date"] <= "2023-06-30" and em_cat[c]["init_conv_px"] > 0 and em_cat[c]["issue_scale"] <= cfg["pool_config"]["max_issue_scale_b"]],
        key=lambda c: em_cat[c]["list_date"],
    )
    selected_active = (priority_redeem[:6] + early_active)[:target_active]

    # 2) Historical delisted CBs listed 2019-2021 to reduce survivorship bias
    delisted_cands = sorted(
        [c for c, e in em_cat.items() if c not in jsl_map and e["delist_date"] and "2022-01-01" <= e["delist_date"] <= "2026-06-01" and e["list_date"] and "2019-01-01" <= e["list_date"] <= "2021-12-31" and e["init_conv_px"] > 0 and e["stock_code"]],
        key=lambda c: e["list_date"] if (e := em_cat[c]) else "",
    )
    selected_delisted = delisted_cands[:target_delisted]

    data_by_code, meta_by_code, val_reports = {}, {}, {}
    cb_meta_records: dict[str, dict[str, Any]] = {}

    for c6 in selected_active + selected_delisted:
        info = em_cat[c6]
        cb_code = info["code"]
        stk_code = info["stock_code"]
        if not stk_code or len(stk_code) < 9:
            continue
        cb_start = max(start_d, info["list_date"]) if info.get("list_date") else start_d
        cb_end = min(end_d, info["delist_date"]) if info.get("delist_date") else end_d
        try:
            cb_df = _fetch_sina_kline(sina_sess, cb_code, cb_start, cb_end, datalen=2000)
            if len(cb_df) < 120:
                continue
            stk_df = yf_src.fetch_etf_history(_to_yf_sym(stk_code), start_d, end_d, include_nav=False)
            stk_df["code"] = stk_code
            if len(stk_df) < 200:
                continue
        except Exception as exc:
            print(f"   SKIP {cb_code}: {exc}")
            continue
        time.sleep(0.05)

        rep_cb = DataIntegrityValidator.validate_etf_df(cb_df, code=cb_code, min_rows=100, max_abs_daily_ret=0.80)
        rep_stk = DataIntegrityValidator.validate_etf_df(stk_df, code=stk_code, min_rows=150, max_abs_daily_ret=0.35)
        if not (rep_cb["passed"] and rep_stk["passed"]):
            print(f"   SKIP invalid {cb_code}: cb={rep_cb['issues']} stk={rep_stk['issues']}")
            continue

        data_by_code[cb_code] = cb_df
        meta_by_code[cb_code] = {"type": "cb", "name": info["name"], "stock_code": stk_code}
        val_reports[cb_code] = rep_cb

        stk_key = f"STK_{stk_code}"
        if stk_code not in data_by_code:
            data_by_code[stk_code] = stk_df
            meta_by_code[stk_code] = {"type": "stock", "name": f"正股_{stk_code}"}
            val_reports[stk_code] = rep_stk

        jsl_info = jsl_map.get(c6, {})
        cb_meta_records[cb_code] = {
            **info,
            "is_active": c6 in jsl_map,
            "rem_scale": jsl_info.get("rem_scale", info["issue_scale"]),
            "live_conv_px": jsl_info.get("live_conv_px", info["init_conv_px"]),
            "redeem_status": jsl_info.get("redeem_status", ""),
            "redeem_hits_live": int(jsl_info.get("redeem_hits_live", 0)),
            "last_trade_date": jsl_info.get("last_trade_date", info["delist_date"]),
        }
        print(f"   OK {cb_code} {info['name']} | rows={len(cb_df)} | stk={stk_code} | active={c6 in jsl_map} | redeem={jsl_info.get('redeem_status','') or jsl_info.get('redeem_hits_live',0)}")

    # Cash harbor ETF mirrored from verified SHA256 snapshot etf_global_macro_v1
    cash_code = cfg["harbor_cash_code"]
    src_data, src_manifest = mgr.load_snapshot("etf_global_macro_v1", verify_hashes=True)
    cash_df = src_data[cash_code].copy()
    cash_df = cash_df[(cash_df["date"] >= start_d) & (cash_df["date"] <= end_d)].reset_index(drop=True)
    data_by_code[cash_code] = cash_df
    meta_by_code[cash_code] = {"type": "cash", "name": "银华日利ETF", "verified_from_snapshot": "etf_global_macro_v1"}
    rep_cash = DataIntegrityValidator.validate_etf_df(cash_df, code=cash_code, min_rows=500, is_money_market=True)
    rep_cash["cross_check"] = src_manifest["symbols"][cash_code]["validation"].get("cross_check", {})
    val_reports[cash_code] = rep_cash

    manifest = mgr.save_snapshot(cfg["snapshot_id"], data_by_code, meta_by_code, val_reports, "sina_cb+yahoo_stock+eastmoney_cb+jsl", start_d, end_d)
    # Persist rich CB metadata alongside manifest
    (mgr.snapshot_dir(cfg["snapshot_id"]) / "cb_meta.json").write_text(json.dumps(cb_meta_records, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_aligned_panel(offline_only: bool = True) -> dict[str, Any]:
    cfg = load_config()
    mgr = SnapshotManager()
    data_by_code, manifest = mgr.load_snapshot(cfg["snapshot_id"], verify_hashes=True)
    cb_meta = json.loads((mgr.snapshot_dir(cfg["snapshot_id"]) / "cb_meta.json").read_text(encoding="utf-8"))

    cash_code = cfg["harbor_cash_code"]
    dates = sorted(data_by_code[cash_code]["date"].tolist())
    cb_codes = sorted(cb_meta.keys())
    n, t_len = len(cb_codes), len(dates)

    cb_close = np.full((n, t_len), np.nan)
    cb_open = np.full((n, t_len), np.nan)
    cb_amt = np.zeros((n, t_len))
    stk_hfq = np.full((n, t_len), np.nan)
    stk_raw = np.full((n, t_len), np.nan)
    conv_val = np.full((n, t_len), np.nan)
    prem_rate = np.full((n, t_len), np.nan)
    double_low = np.full((n, t_len), np.nan)
    redeem_hits = np.zeros((n, t_len), dtype=np.float64)
    tradable = np.zeros((n, t_len), dtype=bool)
    risk_blocked = np.zeros((n, t_len), dtype=bool)
    rem_scale = np.zeros((n, t_len), dtype=np.float64)

    rules = cfg["rules"]
    max_p = float(rules["max_price_demon"])
    max_pr = float(rules["max_prem_demon"])
    hit_lim = int(rules["redeem_hit_limit"])
    min_yrs = float(rules["min_rem_years"])
    dt_arr = pd.to_datetime(dates)

    for i, code in enumerate(cb_codes):
        meta = cb_meta[code]
        cdf = data_by_code[code].set_index("date").reindex(dates)
        sdf = data_by_code[meta["stock_code"]].set_index("date").reindex(dates)
        cb_close[i] = cdf["raw_close"].values.astype(np.float64)
        cb_open[i] = cdf["raw_open"].values.astype(np.float64)
        cb_amt[i] = cdf["amount"].fillna(0.0).values.astype(np.float64)
        stk_hfq[i] = sdf["hfq_close"].ffill().values.astype(np.float64)
        stk_raw[i] = sdf["raw_close"].ffill().values.astype(np.float64)
        # Strictly causal scale for historical backtest (no future 2026 rem_scale leak!)
        rem_scale[i] = float(meta.get("issue_scale") or 5.0)

        # Strictly causal daily conversion price scaled by stock hfq/raw ratio anchored at listing date
        init_cp = float(meta["init_conv_px"])
        valid_c = np.isfinite(cb_close[i]) & (cb_close[i] > 0)
        if not valid_c.any() or not np.isfinite(init_cp) or init_cp <= 0:
            continue
        t0 = int(valid_c.argmax())
        adj_ratio = np.where(stk_raw[i] > 0, stk_hfq[i] / np.maximum(stk_raw[i], 1e-9), np.nan)
        adj_t0 = adj_ratio[t0] if np.isfinite(adj_ratio[t0]) else 1.0
        # If stock split/dividend happened since t0, conv_px adjusts causally: conv_px(t) = init_cp * adj(t0) / adj(t)
        conv_px_t = init_cp * (adj_t0 / np.where(np.isfinite(adj_ratio) & (adj_ratio > 0), adj_ratio, adj_t0))
        conv_val[i] = np.where(np.isfinite(stk_raw[i]) & (conv_px_t > 0), 100.0 * stk_raw[i] / conv_px_t, np.nan)
        prem_rate[i] = np.where(np.isfinite(conv_val[i]) & (conv_val[i] > 1.0), cb_close[i] / conv_val[i] - 1.0, np.nan)
        double_low[i] = cb_close[i] + np.nan_to_num(prem_rate[i], nan=1.0) * 100.0

        # Causal 30D count of days with conv_val >= 130 (after transfer_start)
        tstart = meta.get("transfer_start") or "2099-01-01"
        in_conv = (np.array(dates) >= tstart) & (np.nan_to_num(conv_val[i], nan=0.0) >= 130.0)
        redeem_hits[i] = pd.Series(in_conv.astype(float)).rolling(30, min_periods=1).sum().values

        # Remaining years to expiry
        exp_str = meta.get("expire_date") or "2030-01-01"
        try:
            rem_yrs_arr = (pd.Timestamp(exp_str) - dt_arr).days / 365.25
        except Exception:
            rem_yrs_arr = np.full(t_len, 3.0)

        rating_pass = _rating_ok(meta.get("rating", ""))
        demon = (cb_close[i] > max_p) & (np.nan_to_num(prem_rate[i], nan=0.0) > max_pr)
        near_exp = rem_yrs_arr < min_yrs
        redeem_warn = redeem_hits[i] >= hit_lim
        # Live hard overlay on last bar using real JSL live_conv_px & redeem flags (fixes +1347% fake prem & 奥飞漏检!)
        live_cp = meta.get("live_conv_px")
        if meta.get("is_active") and live_cp and np.isfinite(live_cp) and float(live_cp) > 0:
            last_valid_arr = np.where(valid_c)[0]
            if len(last_valid_arr) > 0:
                lt = int(last_valid_arr[-1])
                if np.isfinite(stk_raw[i, lt]) and stk_raw[i, lt] > 0:
                    cv_live = 100.0 * stk_raw[i, lt] / float(live_cp)
                    conv_val[i, lt] = cv_live
                    prem_rate[i, lt] = cb_close[i, lt] / max(cv_live, 1e-6) - 1.0
                    double_low[i, lt] = cb_close[i, lt] + prem_rate[i, lt] * 100.0
                    if cv_live >= 130.0 and meta.get("redeem_status") != "公告不强赎":
                        redeem_hits[i, lt] = max(redeem_hits[i, lt], float(meta.get("redeem_hits_live", 0)))
        if meta.get("redeem_status") == "已公告强赎" or meta.get("redeem_hits_live", 0) >= hit_lim:
            redeem_warn[-1] = True

        blocked = demon | near_exp | redeem_warn | (not rating_pass)
        risk_blocked[i] = blocked
        # Tradable only on actual trading days with positive open/close & volume and not blocked
        ok_day = valid_c & np.isfinite(cb_open[i]) & (cb_open[i] > 0) & (cb_amt[i] > 0) & (~blocked)
        ok_day[: min(t0 + 10, t_len)] = False
        tradable[i] = ok_day

    cash_df = data_by_code[cash_code].set_index("date").reindex(dates).ffill()
    return {
        "cfg": cfg, "manifest": manifest, "dates": dates, "codes": cb_codes,
        "names": {c: cb_meta[c]["name"] for c in cb_codes}, "cb_meta": cb_meta,
        "cb_close": np.nan_to_num(cb_close, nan=0.0), "cb_open": np.nan_to_num(cb_open, nan=0.0),
        "cb_amt": cb_amt, "stk_hfq": np.nan_to_num(stk_hfq, nan=0.0),
        "conv_val": np.nan_to_num(conv_val, nan=0.0), "prem_rate": np.nan_to_num(prem_rate, nan=0.0),
        "double_low": np.nan_to_num(double_low, nan=200.0), "redeem_hits": redeem_hits,
        "rem_scale": rem_scale, "tradable_mask": tradable, "risk_blocked": risk_blocked,
        "cash_hfq_close": cash_df["hfq_close"].values.astype(np.float64),
        "cash_raw_close": cash_df["raw_close"].values.astype(np.float64),
    }
