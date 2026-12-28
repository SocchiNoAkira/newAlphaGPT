"""Standardized TrackSignal exporter for Track 4C (fund_dca) — V2 3-contestant ready."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.v2_engine import (
    ContestantBModel,
    blend_contestant_scores,
    compute_prior_score_4c,
)
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.paper_broker import PaperBroker
from core_platform.paths import MODELS_DIR
from tracks.fund_dca.backtest import _prepare_fund_cache, compute_core_tilt_weights_4c, compute_target_weights_4c
from tracks.fund_dca.data_fetcher import load_aligned_panel
from tracks.fund_dca.factors_ops import FEATURE_NAMES_4C, VOCAB_4C, compute_features_4c
from tracks.fund_dca.train import _build_raw_tensors, _combine_scores


def generate_signal(offline_only: bool = True, held_codes: set[str] | None = None) -> TrackSignal:
    panel = load_aligned_panel(offline_only=offline_only)
    cfg = panel["cfg"]
    deployed = json.loads((MODELS_DIR / cfg["track_id"] / "deployed_ensemble.json").read_text(encoding="utf-8"))
    formulas = deployed["ensemble_formulas"]
    run_meta = deployed.get("run_meta", {})
    raw_dict, mask_t = _build_raw_tensors(panel)
    feat_t = compute_features_4c(raw_dict, mask_t)
    mask_np = panel["tradable_mask"]
    vm = RPNStackVM(VOCAB_4C)

    v2_mod = deployed.get("v2_model")
    referee_info = None
    if v2_mod:
        feat_np = feat_t.detach().cpu().numpy()
        mats_a = [vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().cpu().numpy() for f in v2_mod["contestant_a_formulas"]]
        score_a = _combine_scores(mats_a, mask_np) if mats_a else compute_prior_score_4c(feat_np, mask_np, FEATURE_NAMES_4C)
        model_b = ContestantBModel.from_dict(v2_mod["contestant_b"])
        score_b = model_b.predict_rank_matrix(feat_np, mask_np)
        score_c = compute_prior_score_4c(feat_np, mask_np, FEATURE_NAMES_4C)
        referee_info = v2_mod["referee"]
        ens_mat = blend_contestant_scores({"A": score_a, "B": score_b, "C": score_c}, referee_info["weights"], mask_np)
        top_k = int(v2_mod.get("winning_top_k", run_meta.get("winning_top_k", cfg["rules"]["top_k"])))
        win_wt = str(v2_mod.get("winning_weighting", run_meta.get("winning_weighting", "equal")))
    else:
        ens_mat = _combine_scores([vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().numpy() for f in formulas], mask_np)
        top_k = int(run_meta.get("winning_top_k", cfg["rules"]["top_k"]))
        win_wt = str(run_meta.get("winning_weighting", "equal"))
    cache = _prepare_fund_cache(panel)

    t = len(panel["dates"]) - 1
    codes, names, cats = panel["codes"], panel["names"], panel["categories"]
    sc_map = panel.get("share_class", {})
    bf_map = panel.get("buy_fee_by_code", {})
    sf_map = panel.get("sell_fee_lt_1y_by_code", {})
    sgzt_latest = panel.get("sgzt_latest", {})
    can_buy = panel.get("can_buy")
    buy_limited = panel.get("buy_limited")
    raw_c = panel["raw_close"].values.T.astype(np.float64)
    rules = cfg["rules"]
    base_dca = float(rules["base_monthly_dca"])
    buffer_rank = top_k + 1
    lim_cap = float(rules.get("limited_buy_weight_cap", 0.05))

    if held_codes is None:
        acct = PaperBroker().load_or_create(cfg["track_id"], cfg["track_name"])
        held_codes = {c for c, p in acct.positions.items() if p.shares > 0}
    held_idxs = {codes.index(c) for c in held_codes if c in codes}

    if win_wt == "core_tilt":
        tgt_arr, order_all = compute_core_tilt_weights_4c(ens_mat[:, t], panel, t)
        target_weights = {}
        buy_ok_idxs = [
            i for i in order_all
            if tgt_arr[i] > 0.005 and ((codes[i] in held_codes) or can_buy is None or bool(can_buy[i, t]))
        ]
        raw_sum = sum(float(tgt_arr[i]) for i in buy_ok_idxs)
        for i in buy_ok_idxs:
            c = codes[i]
            each_w = float(tgt_arr[i]) / max(raw_sum, 1e-9)
            if buy_limited is not None and bool(buy_limited[i, t]) and c not in held_codes:
                target_weights[c] = round(min(each_w, lim_cap), 4)
            else:
                target_weights[c] = round(each_w, 4)
    else:
        desired_idxs, order_all = compute_target_weights_4c(
            ens_mat[:, t], panel, t, held_set=held_idxs, top_k=top_k, buffer_rank=buffer_rank, enforce_can_buy=True,
        )
        target_weights = {}
        if desired_idxs:
            if win_wt == "inv_vol":
                iv = np.array([1.0 / max(float(cache["vol60"][di, t]), 0.03) for di in desired_idxs], dtype=np.float64)
                shares_w = iv / max(float(iv.sum()), 1e-9)
            else:
                shares_w = np.full(len(desired_idxs), 1.0 / len(desired_idxs), dtype=np.float64)
            for idx_d, di in enumerate(desired_idxs):
                c = codes[di]
                each_w = float(shares_w[idx_d])
                if buy_limited is not None and bool(buy_limited[di, t]) and c not in held_codes:
                    target_weights[c] = round(min(each_w, lim_cap), 4)
                else:
                    target_weights[c] = round(each_w, 4)

    candidates, dca_plan = [], []
    for rk, i in enumerate(order_all, 1):
        code = codes[i]
        sc = float(ens_mat[i, t])
        rank250 = float(cache["rank250"][i, t])
        mult = round(float(np.clip(2.0 - 1.5 * rank250, 0.5, 2.0)), 2)
        amt = round(base_dca * mult, 0)
        sg = str(sgzt_latest.get(code, "开放申购"))
        cls_tag = sc_map.get(code, "C")
        bf = float(bf_map.get(code, rules["buy_fee_rate"]))
        sf = float(sf_map.get(code, 0.0))
        fee_txt = f"{cls_tag}类(申{bf:.2%}/<1年赎{sf:.2%})"
        is_blocked = (can_buy is not None and not bool(can_buy[i, t]))
        is_lim = (buy_limited is not None and bool(buy_limited[i, t]))
        status = "BLOCKED" if is_blocked else "PASS"
        if is_blocked:
            note = f"{sg}(暂停买入) | {fee_txt}"
        elif is_lim:
            note = f"{sg}(限额{lim_cap:.0%}/日) | 定投{mult:.2f}x | {fee_txt}"
        else:
            note = f"定投倍数{mult:.2f}x(年分位{rank250:.0%}) | {fee_txt}"
        dca_plan.append({
            "基金": names[code], "代码": code, "申购状态": sg, "份额费用": fee_txt,
            "近1年净值分位": f"{rank250:.0%}",
            "建议定投系数": "暂停" if is_blocked else f"{mult:.2f}x",
            "本期建议定投(元)": "暂停申购" if is_blocked else f"¥{amt:,.0f}",
        })
        candidates.append(CandidateScore(
            code=code, name=names[code], category=cats[code],
            score=round(sc, 4), rank=rk, raw_close=round(float(raw_c[i, t]), 4),
            risk_status=status, note=note,
        ))

    wt_desc = "、".join(f"{names[k]} {v:.0%}" for k, v in target_weights.items())
    dca_test = deployed.get("dca_test", {})
    dca_txt = f"沪深300联接盲测对比：智能定投 {dca_test.get('smart_ret', 0):+.2%} vs 死板定投 {dca_test.get('fixed_ret', 0):+.2%}（超额 {dca_test.get('excess_ret', 0):+.2%}）"
    ref_tag = ""
    if referee_info:
        rw = referee_info["weights"]
        ref_tag = f" [V2裁判权重 A={rw['A']:.0%}/B={rw['B']:.0%}/C={rw['C']:.0%}]"
    return TrackSignal(
        track_id=cfg["track_id"], track_name=cfg["track_name"], signal_date=panel["dates"][t],
        execute_timing="same_day_close_before_15:00 (14:00推送)",
        market_rules=MarketRules(
            t_plus=2, lot_size=1, buy_fee_rate=float(rules["buy_fee_rate"]),
            sell_fee_rate=float(rules["sell_fee_rate"]), slippage_rate=0.0,
            min_hold_days=int(rules["min_hold_days"]), allow_short=False, limit_pct=None,
            buy_fee_by_code={k: float(v) for k, v in bf_map.items()},
            sell_fee_by_code={k: float(v) for k, v in sf_map.items()},
        ),
        target_weights=target_weights, candidate_scores=candidates,
        ensemble_formulas=[f["readable_expr"] for f in formulas],
        ensemble_explanations=[f["chinese_explanation"] for f in formulas],
        summary_text=f"月频慢轮动建议：{wt_desc}（已过滤暂停申购，锁定≥30天免1.5%罚费，按A/C类真实费率核算）。{ref_tag}",
        regime_status="NORMAL",
        snapshot_id=cfg["snapshot_id"], snapshot_sha256=panel["manifest"]["combined_sha256"],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        metadata={
            "currency": "CNY", "initial_capital": float(rules["initial_capital"]),
            "dca_plan": dca_plan, "dca_plan_text": dca_txt,
            "v2_referee": referee_info,
            "deployment_status": (deployed.get("deployment_gate") or {}).get("status", ""),
            "deployment_label": (deployed.get("deployment_gate") or {}).get("label", ""),
        },
    )
