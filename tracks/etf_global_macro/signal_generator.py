"""Standardized TrackSignal exporter for Track 1A (etf_global_macro)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.paper_broker import PaperBroker
from core_platform.paths import MODELS_DIR
from tracks.etf_global_macro.backtest import _compute_ma_array, compute_target_weights_1a
from tracks.etf_global_macro.data_fetcher import load_aligned_panel
from tracks.etf_global_macro.factors_ops import VOCAB_1A, compute_features_1a
from tracks.etf_global_macro.train import _build_raw_tensors, _combine_ensemble_scores


def generate_signal(offline_only: bool = True, held_codes: set[str] | None = None) -> TrackSignal:
    panel = load_aligned_panel(offline_only=offline_only)
    cfg = panel["cfg"]
    model_path = MODELS_DIR / cfg["track_id"] / "deployed_ensemble.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Deployed ensemble not found: {model_path}. Run train first.")
    deployed = json.loads(model_path.read_text(encoding="utf-8"))
    formulas = deployed["ensemble_formulas"]
    run_meta = deployed["run_meta"]

    raw_dict, mask_t = _build_raw_tensors(panel)
    feat_t = compute_features_1a(raw_dict, mask_t)
    vm = RPNStackVM(VOCAB_1A)
    mats = [vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().numpy() for f in formulas]
    ens_mat = _combine_ensemble_scores(mats, panel["tradable_mask"])

    t = len(panel["dates"]) - 1
    sig_date = panel["dates"][t]
    codes = panel["codes"]
    names = panel["names"]
    cats = panel["categories"]
    rules = cfg["rules"]
    raw_close = panel["raw_close"].values.T.astype(np.float64)
    prem = panel["premium_rate"].values.T.astype(np.float64)
    cash_idx = codes.index(cfg["harbor_cash_code"])
    win_wt = str(run_meta.get("winning_weighting", "equal"))

    # Read actual held positions from PaperBroker for exact buffer-rank & QDII-entry parity!
    if held_codes is None:
        acct = PaperBroker().load_or_create(cfg["track_id"], cfg["track_name"])
        held_codes = {c for c, p in acct.positions.items() if p.shares > 0}
    held_idxs = {codes.index(c) for c in held_codes if c in codes}

    w_arr, active_idxs, info = compute_target_weights_1a(
        ens_mat[:, t], panel, t, held_set=held_idxs,
        top_k=int(rules["top_k"]), buffer_rank=int(rules["buffer_rank"]),
        use_shield=bool(rules["abs_momentum_shield"]),
        shield_ma_window=int(rules["shield_ma_window"]),
        weighting=win_wt, apply_qdii_filter=True,
    )

    candidates: list[CandidateScore] = []
    blocked_notes: list[str] = []
    for rank_i, (idx, sc) in enumerate(info["ranked"], 1):
        code = codes[idx]
        p_val = float(prem[idx, t]) if np.isfinite(prem[idx, t]) else None
        status = "PASS"
        note = "合格"
        if idx in info["blocked"]:
            status = "BLOCKED"
            note = info["blocked"][idx]
            blocked_notes.append(f"{names[code]}({note})")
        elif idx in info["shielded"]:
            note = f"跌破{rules['shield_ma_window']}日均线(避险拦截)"
        elif w_arr[idx] > 1e-4:
            note = f"入选目标{w_arr[idx]:.0%}"
        candidates.append(CandidateScore(
            code=code, name=names[code], category=cats[code],
            score=round(sc, 4), rank=rank_i,
            raw_close=round(float(raw_close[idx, t]), 4),
            premium_rate=round(p_val, 5) if p_val is not None else None,
            risk_status=status, note=note,
        ))
    candidates.append(CandidateScore(
        code=codes[cash_idx], name=names[codes[cash_idx]], category=cats[codes[cash_idx]],
        score=0.0, rank=len(info["ranked"]) + 1,
        raw_close=round(float(raw_close[cash_idx, t]), 4),
        premium_rate=round(float(prem[cash_idx, t]), 5) if np.isfinite(prem[cash_idx, t]) else None,
        risk_status="PASS", note="现金避风港",
    ))

    target_weights = {codes[i]: round(float(w_arr[i]), 4) for i in range(len(codes)) if w_arr[i] > 1e-4}
    regime = "DEFENSIVE" if info["shielded"] else "RISK_ON"
    wt_desc = "、".join(f"{names[k]} {v:.0%}" for k, v in target_weights.items())
    extra = f"；风控拦截：{'、'.join(blocked_notes)}" if blocked_notes else ""
    summary = f"建议目标配置（权重模式 {win_wt}）：{wt_desc}{extra}。"

    return TrackSignal(
        track_id=cfg["track_id"],
        track_name=cfg["track_name"],
        signal_date=sig_date,
        execute_timing="next_open",
        market_rules=MarketRules(
            t_plus=1, lot_size=int(rules["lot_size"]),
            buy_fee_rate=float(rules["buy_fee_rate"]),
            sell_fee_rate=float(rules["sell_fee_rate"]),
            slippage_rate=float(rules["slippage_rate"]),
            min_hold_days=0, allow_short=False, limit_pct=0.10,
        ),
        target_weights=target_weights,
        candidate_scores=candidates,
        ensemble_formulas=[f["readable_expr"] for f in formulas],
        ensemble_explanations=[f["chinese_explanation"] for f in formulas],
        summary_text=summary,
        regime_status=regime,
        snapshot_id=cfg["snapshot_id"],
        snapshot_sha256=panel["manifest"]["combined_sha256"],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        metadata={
            "winning_freq": run_meta.get("winning_rebalance_freq"),
            "winning_weighting": run_meta.get("winning_weighting"),
            "deployment_status": (deployed.get("deployment_gate") or {}).get("status", ""),
            "deployment_label": (deployed.get("deployment_gate") or {}).get("label", ""),
        },
    )
