"""Standardized TrackSignal exporter for Track 1B (etf_sector_cn) — V2 3-contestant ready."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.v2_engine import (
    ContestantBModel,
    blend_contestant_scores,
    compute_prior_score_1b,
)
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.paper_broker import PaperBroker
from core_platform.paths import MODELS_DIR
from tracks.etf_sector_cn.backtest import compute_target_weights_1b
from tracks.etf_sector_cn.data_fetcher import load_aligned_panel
from tracks.etf_sector_cn.factors_ops import FEATURE_NAMES, VOCAB_1B, compute_features_1b
from tracks.etf_sector_cn.train import _build_raw_tensors, _rank_avg, _sector_only_mask


def generate_signal(offline_only: bool = True, held_codes: set[str] | None = None) -> TrackSignal:
    panel = load_aligned_panel(offline_only=offline_only)
    cfg = panel["cfg"]
    model_path = MODELS_DIR / cfg["track_id"] / "deployed_ensemble.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Deployed ensemble not found: {model_path}. Run train first.")
    deployed = json.loads(model_path.read_text(encoding="utf-8"))
    formulas = deployed["ensemble_formulas"]

    b_idx = panel["codes"].index(cfg["benchmark_code"])
    sector_count = len(cfg["sector_codes"])
    raw_dict, mask_t = _build_raw_tensors(panel)
    feat_t = compute_features_1b(raw_dict, mask_t, benchmark_idx=b_idx, sector_count=sector_count)
    sector_mask_np = _sector_only_mask(panel)
    vm = RPNStackVM(VOCAB_1B)

    v2_mod = deployed.get("v2_model")
    referee_info = None
    if v2_mod:
        feat_np = feat_t.detach().cpu().numpy()
        mats_a = [vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().cpu().numpy() for f in v2_mod["contestant_a_formulas"]]
        score_a = _rank_avg(mats_a, sector_mask_np) if mats_a else compute_prior_score_1b(feat_np, sector_mask_np, FEATURE_NAMES)
        model_b = ContestantBModel.from_dict(v2_mod["contestant_b"])
        score_b = model_b.predict_rank_matrix(feat_np, sector_mask_np)
        score_c = compute_prior_score_1b(feat_np, sector_mask_np, FEATURE_NAMES)
        referee_info = v2_mod["referee"]
        ens_mat = blend_contestant_scores({"A": score_a, "B": score_b, "C": score_c}, referee_info["weights"], sector_mask_np)
    else:
        mats = [vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().numpy() for f in formulas]
        ens_mat = _rank_avg(mats, sector_mask_np)

    t = len(panel["dates"]) - 1
    sig_date = panel["dates"][t]
    codes = panel["codes"]
    names = panel["names"]
    cats = panel["categories"]
    rules = cfg["rules"]
    raw_close = panel["raw_close"].values.T.astype(np.float64)
    c_idx = codes.index(cfg["harbor_cash_code"])

    if held_codes is None:
        acct = PaperBroker().load_or_create(cfg["track_id"], cfg["track_name"])
        held_codes = {c for c, p in acct.positions.items() if p.shares > 0}
    held_idxs = {codes.index(c) for c in held_codes if c in codes}

    top_k = int(v2_mod.get("winning_top_k", rules["top_k"])) if v2_mod else int(rules["top_k"])
    buffer_rank = int(v2_mod.get("winning_buffer_rank", rules["buffer_rank"])) if v2_mod else int(rules["buffer_rank"])
    w_arr, _, ranked, exp, breadth = compute_target_weights_1b(
        ens_mat[:, t], panel, t, held_set=held_idxs,
        top_k=top_k, buffer_rank=buffer_rank,
        use_market_switch=bool(rules.get("use_market_switch", True)),
    )

    from tracks.etf_sector_cn.backtest import _prepare_sector_cache

    c_data = _prepare_sector_cache(panel)
    hc_1b, ma60_1b = c_data["hfq_close"], c_data["ma60"]
    use_ma60_1b = bool(rules.get("sector_ma60_shield", False))
    candidates: list[CandidateScore] = []
    for rank_i, (idx, sc) in enumerate(ranked, 1):
        code = codes[idx]
        below_ma = use_ma60_1b and np.isfinite(ma60_1b[idx, t]) and (hc_1b[idx, t] < ma60_1b[idx, t])
        note_parts = [f"大盘开关总仓位{exp:.0%}"]
        if below_ma:
            note_parts.append("跌破60日均线(避险拦截)")
        elif w_arr[idx] > 1e-4:
            note_parts.append(f"入选{w_arr[idx]:.0%}")
        candidates.append(CandidateScore(
            code=code, name=names[code], category=cats[code],
            score=round(sc, 4), rank=rank_i,
            raw_close=round(float(raw_close[idx, t]), 4),
            risk_status="PASS", note=" | ".join(note_parts),
        ))
    candidates.append(CandidateScore(
        code=codes[c_idx], name=names[codes[c_idx]], category=cats[codes[c_idx]],
        score=0.0, rank=len(ranked) + 1, raw_close=round(float(raw_close[c_idx, t]), 4),
        risk_status="PASS", note="现金避风港",
    ))

    target_weights = {codes[i]: round(float(w_arr[i]), 4) for i in range(len(codes)) if w_arr[i] > 1e-4}
    regime = "RISK_ON" if exp >= 0.99 else ("CAUTIOUS_50%" if exp >= 0.49 else "BEAR_CASH")
    wt_desc = "、".join(f"{names[k]} {v:.0%}" for k, v in target_weights.items())
    ref_tag = ""
    if referee_info:
        rw = referee_info["weights"]
        ref_tag = f" [V2裁判权重 A={rw['A']:.0%}/B={rw['B']:.0%}/C={rw['C']:.0%}]"
    summary = f"大盘宽度 {breadth:.0%}，总权益开关 {exp:.0%}；建议配置：{wt_desc}。{ref_tag}"

    return TrackSignal(
        track_id=cfg["track_id"], track_name=cfg["track_name"], signal_date=sig_date,
        execute_timing="next_open",
        market_rules=MarketRules(
            t_plus=1, lot_size=int(rules["lot_size"]),
            buy_fee_rate=float(rules["buy_fee_rate"]), sell_fee_rate=float(rules["sell_fee_rate"]),
            slippage_rate=float(rules["slippage_rate"]), min_hold_days=0, allow_short=False, limit_pct=0.10,
        ),
        target_weights=target_weights, candidate_scores=candidates,
        ensemble_formulas=[f["readable_expr"] for f in formulas],
        ensemble_explanations=[f["chinese_explanation"] for f in formulas],
        summary_text=summary, regime_status=regime,
        snapshot_id=cfg["snapshot_id"], snapshot_sha256=panel["manifest"]["combined_sha256"],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        metadata={
            "market_exposure": exp, "sector_breadth_ma20": round(breadth, 4),
            "v2_referee": referee_info,
            "deployment_status": (deployed.get("deployment_gate") or {}).get("status", ""),
            "deployment_label": (deployed.get("deployment_gate") or {}).get("label", ""),
        },
    )
