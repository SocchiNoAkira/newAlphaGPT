"""Standardized TrackSignal exporter for Track 5B (all_weather)."""
from __future__ import annotations

import json
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.paper_broker import PaperBroker
from core_platform.paths import MODELS_DIR
from tracks.all_weather.backtest import _prepare_aw_cache, compute_fenced_target
from tracks.all_weather.data_fetcher import load_aligned_panel
from tracks.all_weather.factors_ops import VOCAB_5B, compute_features_5b
from tracks.all_weather.train import _build_raw_tensors, _combine_scores


def generate_signal(offline_only: bool = True) -> TrackSignal:
    panel = load_aligned_panel(offline_only=offline_only)
    cfg = panel["cfg"]
    deployed = json.loads((MODELS_DIR / cfg["track_id"] / "deployed_ensemble.json").read_text(encoding="utf-8"))
    formulas = deployed["ensemble_formulas"]
    raw_dict, mask_t = _build_raw_tensors(panel)
    eq_idx = panel["codes"].index(cfg["equity_ref_code"])
    feat_t = partial(compute_features_5b, eq_idx=eq_idx)(raw_dict, mask_t)
    vm = RPNStackVM(VOCAB_5B)
    ens_mat = _combine_scores([vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().numpy() for f in formulas])
    cache = _prepare_aw_cache(panel)

    t = len(panel["dates"]) - 1
    codes, names, cats = panel["codes"], panel["names"], panel["categories"]
    raw_c = panel["raw_close"].values.T.astype(np.float64)
    prem_mat = panel["premium_rate"].values.T.astype(np.float64)
    rules = cfg["rules"]
    qdii_idx = codes.index(cfg["qdii_code"])
    qdii_prem = float(prem_mat[qdii_idx, t])
    rp_vec = cache["rp_w"][:, t]
    tgt_vec = compute_fenced_target(
        ens_mat[:, t], rp_vec, panel["w_min"], panel["w_max"],
        lam=float(rules["lambda_tilt"]), qdii_idx=qdii_idx, qdii_prem=qdii_prem,
        max_prem=float(rules["max_qdii_premium"]),
    )

    candidates, target_weights, rp_weights, diff_parts = [], {}, {}, []
    for i, code in enumerate(codes):
        w_ai = round(float(tgt_vec[i]), 4)
        w_rp = round(float(rp_vec[i]), 4)
        target_weights[code] = w_ai
        rp_weights[code] = w_rp
        blocked = (i == qdii_idx and qdii_prem > float(rules["max_qdii_premium"]))
        candidates.append(CandidateScore(
            code=code, name=names[code], category=cats[code],
            score=round(float(ens_mat[i, t]), 4), rank=i + 1,
            raw_close=round(float(raw_c[i, t]), 4),
            premium_rate=round(float(prem_mat[i, t]), 4) if i == qdii_idx else None,
            risk_status="BLOCKED" if blocked else "PASS",
            note=(f"QDII溢价{qdii_prem:+.1%}封顶至下限{panel['w_min'][i]:.0%}" if blocked else f"风险平价{w_rp:.1%}→AI目标{w_ai:.1%}"),
        ))
        diff_parts.append(f"{names[code].split('(')[0]} {w_rp:.0%}→{w_ai:.0%}")

    # Read actual PaperBroker weights to evaluate real ±5% drift threshold!
    acct = PaperBroker().load_or_create(cfg["track_id"], cfg["track_name"])
    eq = max(acct.total_equity, 1.0)
    cur_weights = {c: (acct.positions[c].market_value / eq if c in acct.positions else 0.0) for c in codes}
    drift_thr = float(rules.get("drift_threshold", 0.05))
    max_drift = max((abs(target_weights[c] - cur_weights[c]) for c in codes), default=0.0)
    rebal_needed = (acct.total_equity == acct.initial_capital and not acct.positions) or (max_drift >= drift_thr)
    drift_txt = f"当前最大权重偏离 {max_drift:.1%}（阈值 {drift_thr:.0%}）→ {'需要再平衡' if rebal_needed else '暂无需折腾'}。"

    summary = "全天候五虎将目标配比：" + "、".join(diff_parts) + f"。{drift_txt}"
    return TrackSignal(
        track_id=cfg["track_id"], track_name=cfg["track_name"], signal_date=panel["dates"][t],
        execute_timing="next_open (月频/±5%阈值再平衡)",
        market_rules=MarketRules(
            t_plus=1, lot_size=100, buy_fee_rate=float(rules["buy_fee_rate"]),
            sell_fee_rate=float(rules["sell_fee_rate"]), slippage_rate=float(rules["slippage_rate"]),
            allow_short=False, limit_pct=0.10,
        ),
        target_weights=target_weights, candidate_scores=candidates,
        ensemble_formulas=[f["readable_expr"] for f in formulas],
        ensemble_explanations=[f["chinese_explanation"] for f in formulas],
        summary_text=summary,
        regime_status="DEFENSIVE" if qdii_prem > float(rules["max_qdii_premium"]) else "BALANCED",
        snapshot_id=cfg["snapshot_id"], snapshot_sha256=panel["manifest"]["combined_sha256"],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        metadata={
            "currency": "CNY", "initial_capital": float(rules["initial_capital"]),
            "risk_parity_weights": rp_weights, "rp_vs_ai_text": "；".join(diff_parts),
            "max_weight_drift": round(max_drift, 4), "rebal_needed": rebal_needed,
            "deployment_status": (deployed.get("deployment_gate") or {}).get("status", ""),
            "deployment_label": (deployed.get("deployment_gate") or {}).get("label", ""),
        },
    )
