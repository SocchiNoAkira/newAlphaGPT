"""Standardized TrackSignal exporter for Track 4A (bond_duration) — V2 3-contestant ready."""
from __future__ import annotations

import json
from datetime import datetime
from functools import partial

import numpy as np

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.v2_engine import (
    ContestantBModel,
    blend_contestant_scores,
    compute_prior_score_4a,
)
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.paper_broker import PaperBroker
from core_platform.paths import MODELS_DIR
from tracks.bond_duration.backtest import compute_target_weights_4a
from tracks.bond_duration.data_fetcher import load_aligned_panel
from tracks.bond_duration.factors_ops import FEATURE_NAMES_4A, VOCAB_4A, compute_features_4a
from tracks.bond_duration.train import _build_raw_tensors, _combine_scores, _risky_only_mask


def generate_signal(offline_only: bool = True, held_codes: set[str] | None = None) -> TrackSignal:
    panel = load_aligned_panel(offline_only=offline_only)
    cfg = panel["cfg"]
    deployed = json.loads((MODELS_DIR / cfg["track_id"] / "deployed_ensemble.json").read_text(encoding="utf-8"))
    formulas = deployed["ensemble_formulas"]
    raw_dict, mask_t = _build_raw_tensors(panel)
    long_idx = panel["codes"].index(cfg["long_ref_code"])
    cash_idx = panel["codes"].index(cfg["harbor_cash_code"])
    feat_t = partial(compute_features_4a, long_idx=long_idx, cash_idx=cash_idx)(raw_dict, mask_t)
    risky_mask_np = _risky_only_mask(panel)
    vm = RPNStackVM(VOCAB_4A)

    v2_mod = deployed.get("v2_model")
    referee_info = None
    if v2_mod:
        feat_np = feat_t.detach().cpu().numpy()
        mats_a = [vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().cpu().numpy() for f in v2_mod["contestant_a_formulas"]]
        score_a = _combine_scores(mats_a, risky_mask_np) if mats_a else compute_prior_score_4a(feat_np, risky_mask_np, FEATURE_NAMES_4A)
        model_b = ContestantBModel.from_dict(v2_mod["contestant_b"])
        score_b = model_b.predict_rank_matrix(feat_np, risky_mask_np)
        score_c = compute_prior_score_4a(feat_np, risky_mask_np, FEATURE_NAMES_4A)
        referee_info = v2_mod["referee"]
        ens_mat = blend_contestant_scores({"A": score_a, "B": score_b, "C": score_c}, referee_info["weights"], risky_mask_np)
    else:
        ens_mat = _combine_scores([vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().numpy() for f in formulas], risky_mask_np)

    t = len(panel["dates"]) - 1
    codes, names, cats = panel["codes"], panel["names"], panel["categories"]
    raw_close = panel["raw_close"].values.T.astype(np.float64)
    rules = cfg["rules"]
    short_idx = codes.index(cfg["harbor_short_code"])
    cash_idx = codes.index(cfg["harbor_cash_code"])
    top_k = int(rules["top_k"])

    if held_codes is None:
        acct = PaperBroker().load_or_create(cfg["track_id"], cfg["track_name"])
        held_codes = {c for c, p in acct.positions.items() if p.shares > 0}

    held_idxs = {codes.index(c) for c in held_codes if c in codes}
    w_arr, ranked_info, any_spike = compute_target_weights_4a(
        ens_mat[:, t], panel, t, held_set=held_idxs, top_k=top_k, buffer_rank=int(rules.get("buffer_rank", 3)), vol_shield=True,
    )
    target_weights = {codes[i]: round(float(w_arr[i]), 4) for i in range(len(codes)) if w_arr[i] > 1e-4}

    candidates = []
    alert_cnt = 0
    for rk, (i, sc, spike) in enumerate(ranked_info, 1):
        status = "BLOCKED" if spike else "PASS"
        note = "波动率突变避险拦截" if spike else "合格"
        if spike:
            alert_cnt += 1
        elif codes[i] in target_weights:
            note += f" | 目标{target_weights[codes[i]]:.0%}"
        candidates.append(CandidateScore(
            code=codes[i], name=names[codes[i]], category=cats[codes[i]],
            score=round(sc, 4), rank=rk, raw_close=round(float(raw_close[i, t]), 4),
            risk_status=status, note=note,
        ))
    if codes[short_idx] not in {c.code for c in candidates}:
        candidates.append(CandidateScore(
            code=codes[short_idx], name=names[codes[short_idx]], category=cats[codes[short_idx]],
            score=0.0, rank=len(candidates) + 1, raw_close=round(float(raw_close[short_idx, t]), 4),
            risk_status="PASS", note="短债避险替补",
        ))
    if codes[cash_idx] not in {c.code for c in candidates}:
        candidates.append(CandidateScore(
            code=codes[cash_idx], name=names[codes[cash_idx]], category=cats[codes[cash_idx]],
            score=0.0, rank=len(candidates) + 1, raw_close=round(float(raw_close[cash_idx, t]), 4),
            risk_status="PASS", note="现金避险替补",
        ))

    wt_desc = "、".join(f"{names[k]} {v:.0%}" for k, v in target_weights.items())
    ref_tag = ""
    if referee_info:
        rw = referee_info["weights"]
        ref_tag = f" [V2裁判权重 A={rw['A']:.0%}/B={rw['B']:.0%}/C={rw['C']:.0%}]"
    min_hold_days = int((v2_mod or {}).get("winning_min_hold_days", (deployed.get("run_meta") or {}).get("winning_min_hold_days", rules["min_hold_days"])))
    return TrackSignal(
        track_id=cfg["track_id"], track_name=cfg["track_name"], signal_date=panel["dates"][t],
        execute_timing="next_open",
        market_rules=MarketRules(
            t_plus=0, lot_size=100, buy_fee_rate=float(rules["buy_fee_rate"]),
            sell_fee_rate=float(rules["sell_fee_rate"]), slippage_rate=float(rules["slippage_rate"]),
            min_hold_days=min_hold_days, allow_short=False, limit_pct=0.10,
        ),
        target_weights=target_weights, candidate_scores=candidates,
        ensemble_formulas=[f["readable_expr"] for f in formulas],
        ensemble_explanations=[f["chinese_explanation"] for f in formulas],
        summary_text=f"建议债券久期配置：{wt_desc}。{ref_tag}",
        regime_status="DEFENSIVE" if (alert_cnt > 0 or any_spike) else "NORMAL",
        snapshot_id=cfg["snapshot_id"], snapshot_sha256=panel["manifest"]["combined_sha256"],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        metadata={
            "currency": "CNY", "initial_capital": float(rules["initial_capital"]), "held_count": len(held_codes),
            "v2_referee": referee_info,
            "deployment_status": (deployed.get("deployment_gate") or {}).get("status", ""),
            "deployment_label": (deployed.get("deployment_gate") or {}).get("label", ""),
        },
    )
