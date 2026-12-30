"""Standardized TrackSignal exporter for Track 5A (us_hk_etf, USD) — V2 3-contestant ready."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.v2_engine import (
    ContestantBModel,
    blend_contestant_scores,
    compute_prior_score_5a,
)
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.paper_broker import PaperBroker
from core_platform.paths import MODELS_DIR
from tracks.us_hk_etf.backtest import compute_target_weights_5a
from tracks.us_hk_etf.data_fetcher import load_aligned_panel
from tracks.us_hk_etf.factors_ops import FEATURE_NAMES_5A, VOCAB_5A, compute_features_5a
from tracks.us_hk_etf.train import _build_raw_tensors, _combine_scores, _risky_only_mask


def generate_signal(offline_only: bool = True, held_codes: set[str] | None = None) -> TrackSignal:
    panel = load_aligned_panel(offline_only=offline_only)
    cfg = panel["cfg"]
    deployed = json.loads((MODELS_DIR / cfg["track_id"] / "deployed_ensemble.json").read_text(encoding="utf-8"))
    formulas = deployed["ensemble_formulas"]
    run_meta = deployed["run_meta"]
    raw_dict, mask_t = _build_raw_tensors(panel)
    feat_t = compute_features_5a(raw_dict, mask_t)
    risky_mask_np = _risky_only_mask(panel)
    vm = RPNStackVM(VOCAB_5A)

    v2_mod = deployed.get("v2_model")
    referee_info = None
    if v2_mod:
        feat_np = feat_t.detach().cpu().numpy()
        mats_a = [vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().cpu().numpy() for f in v2_mod["contestant_a_formulas"]]
        score_a = _combine_scores(mats_a, risky_mask_np) if mats_a else compute_prior_score_5a(feat_np, risky_mask_np, FEATURE_NAMES_5A)
        model_b = ContestantBModel.from_dict(v2_mod["contestant_b"])
        score_b = model_b.predict_rank_matrix(feat_np, risky_mask_np)
        score_c = compute_prior_score_5a(feat_np, risky_mask_np, FEATURE_NAMES_5A)
        referee_info = v2_mod["referee"]
        ens_mat = blend_contestant_scores({"A": score_a, "B": score_b, "C": score_c}, referee_info["weights"], risky_mask_np)
        win_wt = str(v2_mod.get("winning_weighting", run_meta.get("winning_weighting", "equal")))
        win_freq = str(v2_mod.get("winning_freq", run_meta.get("winning_freq", "staggered_biweekly")))
    else:
        ens_mat = _combine_scores([vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().numpy() for f in formulas], risky_mask_np)
        win_wt = str(run_meta.get("winning_weighting", "equal"))
        win_freq = str(run_meta.get("winning_freq", "weekly"))

    t = len(panel["dates"]) - 1
    codes, names, cats = panel["codes"], panel["names"], panel["categories"]
    cash_idx = codes.index(cfg["harbor_cash_code"])
    raw_c = panel["raw_close"].values.T.astype(np.float64)
    rules = cfg["rules"]
    top_k = int(rules["top_k"])
    buffer_rank = int(rules.get("buffer_rank", 3))
    vix_now = float(panel["vix"][t])
    yspread_now = float(panel["tnx"][t] - panel["irx"][t])

    if held_codes is None:
        acct = PaperBroker().load_or_create(cfg["track_id"], cfg["track_name"])
        held_codes = {c for c, p in acct.positions.items() if p.shares > 0}
    held_idxs = {codes.index(c) for c in held_codes if c in codes}

    w_arr, ranked_info, gross = compute_target_weights_5a(
        ens_mat[:, t], panel, t, held_set=held_idxs, top_k=top_k, buffer_rank=buffer_rank, weighting=win_wt,
    )
    target_weights = {codes[i]: round(float(w_arr[i]), 4) for i in range(len(codes)) if w_arr[i] > 1e-4}

    candidates = []
    shield_cnt = 0
    for rk, (i, sc, shielded) in enumerate(ranked_info, 1):
        if shielded and rk <= top_k:
            shield_cnt += 1
        note = "跌破MA60/利率飙升避险" if shielded else "合格"
        if codes[i] in target_weights:
            note += f" | 目标{target_weights[codes[i]]:.0%}"
        candidates.append(CandidateScore(
            code=codes[i], name=names[codes[i]], category=cats[codes[i]],
            score=round(sc, 4), rank=rk, raw_close=round(float(raw_c[i, t]), 2),
            risk_status="PASS", note=note,
        ))
    candidates.append(CandidateScore(
        code=codes[cash_idx], name=names[codes[cash_idx]], category=cats[codes[cash_idx]],
        score=0.0, rank=len(ranked_info) + 1, raw_close=round(float(raw_c[cash_idx, t]), 2),
        risk_status="PASS", note=f"美元短债避风港 | VIX={vix_now:.1f} | 10Y-3M={yspread_now:+.2f}%",
    ))

    wt_desc = "、".join(f"{names[k]} {v:.0%}" for k, v in target_weights.items())
    ref_tag = ""
    if referee_info:
        rw = referee_info["weights"]
        ref_tag = f" [V2裁判权重 A={rw['A']:.0%}/B={rw['B']:.0%}/C={rw['C']:.0%}]"
    return TrackSignal(
        track_id=cfg["track_id"], track_name=cfg["track_name"], signal_date=panel["dates"][t],
        execute_timing="next_open (美股T+0)",
        market_rules=MarketRules(
            t_plus=0, lot_size=1, buy_fee_rate=float(rules["buy_fee_rate"]),
            sell_fee_rate=float(rules["sell_fee_rate"]), slippage_rate=float(rules["slippage_rate"]),
            allow_short=False, limit_pct=None,
        ),
        target_weights=target_weights, candidate_scores=candidates,
        ensemble_formulas=[f["readable_expr"] for f in formulas],
        ensemble_explanations=[f["chinese_explanation"] for f in formulas],
        summary_text=f"建议美元账户配置（freq={win_freq}, weighting={win_wt}）：{wt_desc}（当前VIX={vix_now:.1f}，期限利差={yspread_now:+.2f}%）。{ref_tag}",
        regime_status="DEFENSIVE" if (shield_cnt > 0 or gross < 0.99) else "RISK_ON",
        snapshot_id=cfg["snapshot_id"], snapshot_sha256=panel["manifest"]["combined_sha256"],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        metadata={
            "currency": "USD", "initial_capital": float(rules["initial_capital"]),
            "latest_vix": round(vix_now, 2), "latest_yield_spread": round(yspread_now, 3),
            "winning_freq": win_freq, "winning_weighting": win_wt,
            "v2_referee": referee_info,
            "deployment_status": (deployed.get("deployment_gate") or {}).get("status", ""),
            "deployment_label": (deployed.get("deployment_gate") or {}).get("label", ""),
        },
    )
