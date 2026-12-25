"""Standardized TrackSignal exporter for Track 3 (ashare_stocks)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.paper_broker import PaperBroker
from core_platform.paths import MODELS_DIR
from tracks.ashare_stocks.backtest import compute_target_weights_3
from tracks.ashare_stocks.data_fetcher import load_aligned_panel
from tracks.ashare_stocks.factors_ops import VOCAB_3, compute_features_3
from tracks.ashare_stocks.train import _build_raw_tensors, _combine_scores


def generate_signal(offline_only: bool = True, held_codes: set[str] | None = None) -> TrackSignal:
    panel = load_aligned_panel(offline_only=offline_only)
    cfg = panel["cfg"]
    deployed = json.loads((MODELS_DIR / cfg["track_id"] / "deployed_ensemble.json").read_text(encoding="utf-8"))
    formulas = deployed["ensemble_formulas"]
    run_meta = deployed["run_meta"]
    raw_dict, mask_t = _build_raw_tensors(panel)
    feat_t = compute_features_3(raw_dict, mask_t)
    vm = RPNStackVM(VOCAB_3)
    ens_mat = _combine_scores([vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().numpy() for f in formulas], panel["tradable_mask"])

    t = len(panel["dates"]) - 1
    codes, names, inds = panel["codes"], panel["names"], panel["industries"]
    rules = cfg["rules"]
    top_k = int(rules["top_k"])
    buffer_rank = int(rules.get("buffer_rank", 14))
    max_ind = int(rules["max_per_industry"])
    init_cap = float(rules["initial_capital"])
    use_reg = bool(run_meta.get("winning_use_regime", False))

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

    # NEVER slice off cash harbor, target_weights, or held positions!
    keep_codes = set(target_weights.keys()) | held_codes | ({cfg["harbor_cash_code"]} if target_gross < 0.99 else set())
    display_cands = [c for c in candidates if c.rank <= 20 or c.code in keep_codes]

    wt_desc = "、".join(f"{names.get(k, k)} {v:.0%}" for k, v in target_weights.items())
    return TrackSignal(
        track_id=cfg["track_id"], track_name=cfg["track_name"], signal_date=panel["dates"][t],
        execute_timing=f"next_open ({run_meta.get('winning_rebalance_freq', 'weekly')}调仓)",
        market_rules=MarketRules(
            t_plus=1, lot_size=100, buy_fee_rate=float(rules["buy_fee_rate"]),
            sell_fee_rate=float(rules["sell_fee_rate"]), slippage_rate=float(rules["slippage_rate"]),
            allow_short=False, limit_pct=0.10,
        ),
        target_weights=target_weights, candidate_scores=display_cands,
        ensemble_formulas=[f["readable_expr"] for f in formulas],
        ensemble_explanations=[f["chinese_explanation"] for f in formulas],
        summary_text=f"建议周度持股（总股票仓位 {target_gross:.0%}）：{wt_desc}。",
        regime_status="DEFENSIVE" if target_gross < 0.99 else "RISK_ON",
        snapshot_id=cfg["snapshot_id"], snapshot_sha256=panel["manifest"]["combined_sha256"],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        metadata={
            "currency": "CNY", "initial_capital": init_cap,
            "winning_freq": run_meta.get("winning_rebalance_freq", "weekly"),
            "deployment_status": (deployed.get("deployment_gate") or {}).get("status", ""),
            "deployment_label": (deployed.get("deployment_gate") or {}).get("label", ""),
        },
    )
