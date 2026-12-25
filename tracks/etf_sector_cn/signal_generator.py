"""Standardized TrackSignal exporter for Track 1B (etf_sector_cn)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.paper_broker import PaperBroker
from core_platform.paths import MODELS_DIR
from tracks.etf_sector_cn.backtest import compute_target_weights_1b
from tracks.etf_sector_cn.data_fetcher import load_aligned_panel
from tracks.etf_sector_cn.factors_ops import VOCAB_1B, compute_features_1b
from tracks.etf_sector_cn.train import _build_raw_tensors, _rank_avg


def generate_signal(offline_only: bool = True, held_codes: set[str] | None = None) -> TrackSignal:
    panel = load_aligned_panel(offline_only=offline_only)
    cfg = panel["cfg"]
    model_path = MODELS_DIR / cfg["track_id"] / "deployed_ensemble.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Deployed ensemble not found: {model_path}. Run train first.")
    deployed = json.loads(model_path.read_text(encoding="utf-8"))
    formulas = deployed["ensemble_formulas"]

    b_idx = panel["codes"].index(cfg["benchmark_code"])
    raw_dict, mask_t = _build_raw_tensors(panel)
    feat_t = compute_features_1b(raw_dict, mask_t, benchmark_idx=b_idx)
    vm = RPNStackVM(VOCAB_1B)
    mats = [vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().numpy() for f in formulas]
    ens_mat = _rank_avg(mats, panel["tradable_mask"])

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

    w_arr, _, ranked, exp, breadth = compute_target_weights_1b(
        ens_mat[:, t], panel, t, held_set=held_idxs,
        top_k=int(rules["top_k"]), buffer_rank=int(rules["buffer_rank"]),
        use_market_switch=bool(rules.get("use_market_switch", True)),
    )

    candidates: list[CandidateScore] = []
    for rank_i, (idx, sc) in enumerate(ranked, 1):
        code = codes[idx]
        candidates.append(CandidateScore(
            code=code, name=names[code], category=cats[code],
            score=round(sc, 4), rank=rank_i,
            raw_close=round(float(raw_close[idx, t]), 4),
            risk_status="PASS", note=f"大盘开关总仓位{exp:.0%}" + (f" | 入选{w_arr[idx]:.0%}" if w_arr[idx] > 1e-4 else ""),
        ))
    candidates.append(CandidateScore(
        code=codes[c_idx], name=names[codes[c_idx]], category=cats[codes[c_idx]],
        score=0.0, rank=len(ranked) + 1, raw_close=round(float(raw_close[c_idx, t]), 4),
        risk_status="PASS", note="现金避风港",
    ))

    target_weights = {codes[i]: round(float(w_arr[i]), 4) for i in range(len(codes)) if w_arr[i] > 1e-4}
    regime = "RISK_ON" if exp >= 0.99 else ("CAUTIOUS_50%" if exp >= 0.49 else "BEAR_CASH")
    wt_desc = "、".join(f"{names[k]} {v:.0%}" for k, v in target_weights.items())
    summary = f"大盘宽度 {breadth:.0%}，总权益开关 {exp:.0%}；建议配置：{wt_desc}。"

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
            "deployment_status": (deployed.get("deployment_gate") or {}).get("status", ""),
            "deployment_label": (deployed.get("deployment_gate") or {}).get("label", ""),
        },
    )
