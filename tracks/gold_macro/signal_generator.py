"""Standardized TrackSignal exporter for Track 2 (gold_macro)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.paths import MODELS_DIR
from tracks.gold_macro.backtest import _prepare_gold_cache, score_to_target_weights
from tracks.gold_macro.data_fetcher import load_aligned_panel
from tracks.gold_macro.factors_ops import VOCAB_2, compute_features_2
from tracks.gold_macro.train import _build_raw_tensors, _combine_scores_1d


def generate_signal(offline_only: bool = True) -> TrackSignal:
    panel = load_aligned_panel(offline_only=offline_only)
    cfg = panel["cfg"]
    deployed = json.loads((MODELS_DIR / cfg["track_id"] / "deployed_ensemble.json").read_text(encoding="utf-8"))
    formulas = deployed["ensemble_formulas"]
    run_meta = deployed["run_meta"]

    raw_dict, mask_t = _build_raw_tensors(panel)
    feat_t = compute_features_2(raw_dict, mask_t)
    vm = RPNStackVM(VOCAB_2)
    ens_1d = _combine_scores_1d([vm.execute(f["tokens"], feat_t, tradable_mask=mask_t)[0].detach().numpy() for f in formulas])
    cache = _prepare_gold_cache(panel)
    rules = cfg["rules"]
    w_arr = score_to_target_weights(
        ens_1d, cache["vol20"], cache["us_gc_ret"],
        target_vol=float(rules["target_vol"]), jump_cap=float(rules["overnight_jump_cap"]),
        min_hold_days=int(run_meta.get("winning_min_hold_days", 5)),
        gc=panel["gold_hfq_close"], ma60=cache["ma60"],
    )

    t = len(panel["dates"]) - 1
    gw = round(float(w_arr[t]), 4)
    cw = round(max(0.0, 1.0 - gw), 4)
    target_weights = {}
    if gw > 1e-4:
        target_weights[cfg["primary_code"]] = gw
    if cw > 1e-4:
        target_weights[cfg["harbor_cash_code"]] = cw

    jump_flag = bool(cache["us_gc_ret"][t] > float(rules["overnight_jump_cap"]))
    candidates = [
        CandidateScore(
            code=cfg["primary_code"], name="华安黄金ETF", category="黄金主标的",
            score=round(float(ens_1d[t]), 4), rank=1,
            raw_close=round(float(panel["gold_raw_close"][t]), 4),
            risk_status="PASS", note=f"隔夜COMEX涨跌幅 {cache['us_gc_ret'][t]:+.2%} | 20日年化波动 {cache['vol20'][t]:.1%}" + (" (触发跳涨分批保护)" if jump_flag else ""),
        ),
        CandidateScore(
            code=cfg["harbor_cash_code"], name="银华日利ETF", category="现金避险",
            score=0.0, rank=2, raw_close=round(float(panel["cash_raw_close"][t]), 4),
            risk_status="PASS", note="空仓避险吃货基收益",
        ),
    ]
    regime = "RISK_ON" if gw >= 0.6 else ("BALANCED" if gw >= 0.25 else "DEFENSIVE")
    summary = f"建议黄金仓位 {gw:.0%}（{cfg['primary_code']}）、现金避险 {cw:.0%}（{cfg['harbor_cash_code']}）。"
    return TrackSignal(
        track_id=cfg["track_id"], track_name=cfg["track_name"], signal_date=panel["dates"][t],
        execute_timing="next_open (09:15隔夜美盘复核)",
        market_rules=MarketRules(
            t_plus=0, lot_size=100,
            buy_fee_rate=float(rules["buy_fee_rate"]), sell_fee_rate=float(rules["sell_fee_rate"]),
            slippage_rate=float(rules["slippage_rate"]), allow_short=False, limit_pct=0.10,
        ),
        target_weights=target_weights, candidate_scores=candidates,
        ensemble_formulas=[f["readable_expr"] for f in formulas],
        ensemble_explanations=[f["chinese_explanation"] for f in formulas],
        summary_text=summary, regime_status=regime,
        snapshot_id=cfg["snapshot_id"], snapshot_sha256=panel["manifest"]["combined_sha256"],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        metadata={
            "currency": "CNY", "initial_capital": float(rules["initial_capital"]),
            "channel_comparison": deployed.get("channel_comparison", []),
            "channel_note": "优先用场内黄金ETF(万三费率)；若买银行积存金(约0.5%点差)，仅建议参考周/月级大信号。",
            "deployment_status": (deployed.get("deployment_gate") or {}).get("status", ""),
            "deployment_label": (deployed.get("deployment_gate") or {}).get("label", ""),
        },
    )
