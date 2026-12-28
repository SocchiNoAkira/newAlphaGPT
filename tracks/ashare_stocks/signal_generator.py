"""Standardized TrackSignal exporter for Track 3 (ashare_stocks) — V2 3-contestant ready."""
from __future__ import annotations

import json
from datetime import datetime

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.v2_engine import (
    ContestantBModel,
    blend_contestant_scores,
    compute_prior_score_3,
)
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.paper_broker import PaperBroker
from core_platform.paths import MODELS_DIR
from tracks.ashare_stocks.backtest import compute_target_weights_3
from tracks.ashare_stocks.data_fetcher import load_aligned_panel
from tracks.ashare_stocks.factors_ops import FEATURE_NAMES_3, VOCAB_3, compute_features_3
from tracks.ashare_stocks.train import _build_raw_tensors, _combine_scores


def generate_signal(offline_only: bool = True, held_codes: set[str] | None = None) -> TrackSignal:
    panel = load_aligned_panel(offline_only=offline_only)
    cfg = panel["cfg"]
    deployed = json.loads((MODELS_DIR / cfg["track_id"] / "deployed_ensemble.json").read_text(encoding="utf-8"))
    formulas = deployed["ensemble_formulas"]
    run_meta = deployed["run_meta"]
    raw_dict, mask_t = _build_raw_tensors(panel)
    feat_t = compute_features_3(raw_dict, mask_t)
    mask_np = panel["tradable_mask"]
    vm = RPNStackVM(VOCAB_3)

    v2_mod = deployed.get("v2_model")
    referee_info = None
    if v2_mod:
        feat_np = feat_t.detach().cpu().numpy()
        mats_a = [vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().cpu().numpy() for f in v2_mod["contestant_a_formulas"]]
        score_a = _combine_scores(mats_a, mask_np) if mats_a else compute_prior_score_3(feat_np, mask_np, FEATURE_NAMES_3)
        model_b = ContestantBModel.from_dict(v2_mod["contestant_b"])
        score_b = model_b.predict_rank_matrix(feat_np, mask_np)
        score_c = compute_prior_score_3(feat_np, mask_np, FEATURE_NAMES_3)
        referee_info = v2_mod["referee"]
        ens_mat = blend_contestant_scores(
            {"A": score_a, "B": score_b, "C": score_c},
            referee_info["weights"],
            mask_np,
        )
        win_freq = str(v2_mod.get("winning_freq", run_meta.get("winning_rebalance_freq", "staggered_biweekly")))
        use_reg = bool(v2_mod.get("winning_use_regime", run_meta.get("winning_use_regime", False)))
    else:
        ens_mat = _combine_scores([vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().numpy() for f in formulas], mask_np)
        win_freq = str(run_meta.get("winning_rebalance_freq", "weekly"))
        use_reg = bool(run_meta.get("winning_use_regime", False))

    t = len(panel["dates"]) - 1
    codes, names, inds = panel["codes"], panel["names"], panel["industries"]
    rules = cfg["rules"]
    top_k = int(rules["top_k"])
    buffer_rank = int(rules.get("buffer_rank", 14))
    max_ind = int(rules["max_per_industry"])
    init_cap = float(rules["initial_capital"])

    acct = None
    if held_codes is None:
        acct = PaperBroker().load_or_create(cfg["track_id"], cfg["track_name"])
        held_codes = {c for c, p in acct.positions.items() if p.shares > 0}
        eq_now = max(acct.total_equity, init_cap * 0.5)
    else:
        eq_now = init_cap
    held_idxs = {codes.index(c) for c in held_codes if c in codes}

    desired_w, chosen_idxs, _, target_gross = compute_target_weights_3(
        ens_mat[:, t], panel, t, held_set=held_idxs, top_k=top_k, buffer_rank=buffer_rank,
        max_per_industry=max_ind, use_regime=use_reg, eq_now=eq_now,
    )
    target_weights = {codes[i]: round(float(desired_w[i]), 4) for i in chosen_idxs if desired_w[i] > 1e-4}
    slot_budget = eq_now * (target_gross / max(top_k, 1))

    order = sorted([(i, float(ens_mat[i, t])) for i in range(len(codes))], key=lambda x: x[1], reverse=True)
    candidates = []
    for rk, (i, sc) in enumerate(order, 1):
        px = float(panel["raw_close"][i, t])
        ok_mask = bool(panel["tradable_mask"][i, t])
        status, note = "PASS", "合格"
        if not ok_mask:
            status, note = "BLOCKED", "ST/停牌/成交额不足"
        elif px * 100.0 > slot_budget * 1.15:
            status, note = "BLOCKED", f"一手({px*100:,.0f}元)超单槽预算"
        elif codes[i] in target_weights:
            note = f"入选 | 目标{target_weights[codes[i]]:.1%}"
        candidates.append(CandidateScore(
            code=codes[i], name=names[codes[i]], category=inds[codes[i]],
            score=round(sc, 4), rank=rk, raw_close=round(px, 2),
            risk_status=status, note=note,
        ))

    if target_gross < 0.99:
        candidates.append(CandidateScore(
            code=cfg["harbor_cash_code"], name="银华日利ETF", category="现金避险",
            score=0.0, rank=len(order) + 1, raw_close=round(float(panel["cash_raw_close"][t]), 4),
            risk_status="PASS", note="大盘破60日线降仓避险",
        ))
        target_weights[cfg["harbor_cash_code"]] = round(max(0.0, 1.0 - sum(target_weights.values())), 4)

    keep_codes = set(target_weights.keys()) | held_codes | ({cfg["harbor_cash_code"]} if target_gross < 0.99 else set())
    display_cands = [c for c in candidates if c.rank <= 20 or c.code in keep_codes]

    max_drift = 1.0
    if acct is not None and acct.positions and acct.total_equity > 0:
        all_c = set(acct.positions.keys()) | set(target_weights.keys())
        max_drift = max(
            abs((acct.positions[c].market_value / acct.total_equity if c in acct.positions else 0.0) - target_weights.get(c, 0.0))
            for c in all_c
        )
    regime = "DEFENSIVE" if target_gross < 0.99 else "RISK_ON"
    rebal_needed = bool(max_drift >= 0.05 or regime == "DEFENSIVE")

    wt_desc = "、".join(f"{names.get(k, k)} {v:.0%}" for k, v in target_weights.items())
    ref_tag = ""
    if referee_info:
        rw = referee_info["weights"]
        ref_tag = f" [V2裁判权重 A={rw['A']:.0%}/B={rw['B']:.0%}/C={rw['C']:.0%}]"
    return TrackSignal(
        track_id=cfg["track_id"], track_name=cfg["track_name"], signal_date=panel["dates"][t],
        execute_timing=f"next_open ({win_freq}调仓)",
        market_rules=MarketRules(
            t_plus=1, lot_size=100, buy_fee_rate=float(rules["buy_fee_rate"]),
            sell_fee_rate=float(rules["sell_fee_rate"]), slippage_rate=float(rules["slippage_rate"]),
            allow_short=False, limit_pct=0.10,
        ),
        target_weights=target_weights, candidate_scores=display_cands,
        ensemble_formulas=[f["readable_expr"] for f in formulas],
        ensemble_explanations=[f["chinese_explanation"] for f in formulas],
        summary_text=f"建议持股（总股票仓位 {target_gross:.0%}，{win_freq}）：{wt_desc}。{ref_tag}",
        regime_status=regime,
        snapshot_id=cfg["snapshot_id"], snapshot_sha256=panel["manifest"]["combined_sha256"],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        metadata={
            "currency": "CNY", "initial_capital": init_cap,
            "winning_freq": win_freq,
            "winning_min_hold_days": 0,
            "rebal_needed": rebal_needed,
            "max_weight_drift": round(float(max_drift), 4),
            "v2_referee": referee_info,
            "deployment_status": (deployed.get("deployment_gate") or {}).get("status", ""),
            "deployment_label": (deployed.get("deployment_gate") or {}).get("label", ""),
        },
    )
