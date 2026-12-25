"""Standardized TrackSignal exporter for Track 4B (cb_enhance) with forced-redemption veto."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.paper_broker import PaperBroker
from core_platform.paths import MODELS_DIR
from tracks.cb_enhance.backtest import compute_target_weights_4b
from tracks.cb_enhance.data_fetcher import load_aligned_panel
from tracks.cb_enhance.factors_ops import VOCAB_4B, compute_features_4b
from tracks.cb_enhance.train import _build_raw_tensors, _combine_scores


def generate_signal(offline_only: bool = True, held_codes: set[str] | None = None) -> TrackSignal:
    panel = load_aligned_panel(offline_only=offline_only)
    cfg = panel["cfg"]
    deployed = json.loads((MODELS_DIR / cfg["track_id"] / "deployed_ensemble.json").read_text(encoding="utf-8"))
    formulas = deployed["ensemble_formulas"]
    raw_dict, mask_t = _build_raw_tensors(panel)
    feat_t = compute_features_4b(raw_dict, mask_t)
    vm = RPNStackVM(VOCAB_4B)
    ens_mat = _combine_scores([vm.execute(f["tokens"], feat_t, tradable_mask=mask_t).detach().numpy() for f in formulas], panel["tradable_mask"])

    t = len(panel["dates"]) - 1
    codes, names, cb_meta = panel["codes"], panel["names"], panel["cb_meta"]
    rules = cfg["rules"]
    top_k = int(rules["top_k"])
    buffer_rank = int(rules.get("buffer_rank", 12))

    if held_codes is None:
        acct = PaperBroker().load_or_create(cfg["track_id"], cfg["track_name"])
        held_codes = {c for c, p in acct.positions.items() if p.shares > 0}
    held_idxs = {codes.index(c) for c in held_codes if c in codes}

    w_arr, chosen_idxs = compute_target_weights_4b(
        ens_mat[:, t], panel, t, held_set=held_idxs, top_k=top_k, buffer_rank=buffer_rank,
    )
    target_weights = {codes[i]: round(float(w_arr[i]), 4) for i in chosen_idxs if w_arr[i] > 1e-4}

    order = sorted([(i, float(ens_mat[i, t])) for i in range(len(codes))], key=lambda x: x[1], reverse=True)
    candidates, blocked_names = [], []
    for rk, (i, sc) in enumerate(order, 1):
        code = codes[i]
        m = cb_meta[code]
        px = float(panel["cb_close"][i, t])
        prem = float(panel["prem_rate"][i, t])
        status, note = "PASS", f"双低={panel['double_low'][i, t]:.1f}"
        if not m.get("is_active", True):
            status, note = "UNTRADABLE", "历史已退市"
        elif m.get("redeem_status") == "已公告强赎":
            status, note = "BLOCKED", "已公告强赎(一票否决!)"
            blocked_names.append(f"{names[code]}(已公告强赎)")
        elif m.get("redeem_hits_live", 0) >= int(rules["redeem_hit_limit"]) or panel["redeem_hits"][i, t] >= int(rules["redeem_hit_limit"]):
            status, note = "BLOCKED", f"强赎计数达红线({max(int(m.get('redeem_hits_live', 0)), int(panel['redeem_hits'][i, t]))}/15)"
            blocked_names.append(f"{names[code]}(临近强赎)")
        elif px > float(rules["max_price_demon"]) and prem > float(rules["max_prem_demon"]):
            status, note = "BLOCKED", f"双高妖债(价{px:.0f}/溢{prem:.0%})"
            blocked_names.append(f"{names[code]}(双高妖债)")
        elif not panel["tradable_mask"][i, t]:
            status, note = "BLOCKED", "流动性/临期/评级过滤"
        if code in target_weights:
            note += f" | 目标{target_weights[code]:.1%}"
        candidates.append(CandidateScore(
            code=code, name=names[code], category="可转债",
            score=round(sc, 4), rank=rk, raw_close=round(px, 3),
            premium_rate=round(prem, 4), risk_status=status, note=note,
        ))

    # Never slice off target_weights, held positions, or active BLOCKED redemption warnings!
    keep_codes = set(target_weights.keys()) | held_codes
    display_cands = [c for c in candidates if c.rank <= 25 or c.code in keep_codes or (c.risk_status == "BLOCKED" and "强赎" in c.note)]

    wt_desc = "、".join(f"{names[k]} {v:.1%}" for k, v in target_weights.items())
    b_txt = f"；强赎/风控拦截：{'、'.join(blocked_names[:6])}" if blocked_names else ""
    return TrackSignal(
        track_id=cfg["track_id"], track_name=cfg["track_name"], signal_date=panel["dates"][t],
        execute_timing="next_open (周频T+0分散轮动)",
        market_rules=MarketRules(
            t_plus=0, lot_size=10, buy_fee_rate=float(rules["buy_fee_rate"]),
            sell_fee_rate=float(rules["sell_fee_rate"]), slippage_rate=float(rules["slippage_rate"]),
            allow_short=False, limit_pct=0.20,
        ),
        target_weights=target_weights, candidate_scores=display_cands,
        ensemble_formulas=[f["readable_expr"] for f in formulas],
        ensemble_explanations=[f["chinese_explanation"] for f in formulas],
        summary_text=f"[研究实验·历史下修受限] 建议分散持有 {len(target_weights)} 只可转债：{wt_desc}{b_txt}。",
        regime_status="DEFENSIVE" if len(blocked_names) >= 3 else "NORMAL",
        snapshot_id=cfg["snapshot_id"], snapshot_sha256=panel["manifest"]["combined_sha256"],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        metadata={
            "currency": "CNY", "initial_capital": float(rules["initial_capital"]),
            "research_status": cfg.get("research_status", ""),
            "deployment_status": (deployed.get("deployment_gate") or {}).get("status", ""),
            "deployment_label": (deployed.get("deployment_gate") or {}).get("label", ""),
        },
    )
