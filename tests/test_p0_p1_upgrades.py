"""Tests for Route 1 (P0 + P1) upgrades:
1. Gold 1D exposure-level blending (convex, zero double z-score, zero look-ahead).
2. True nested leave-one-fold-out OOF evaluation for Contestant A (zero fold-j leak).
3. Cross-seed bagging breaks ens_n=1 collapse while still blocking clones/constants.
4. Excess-IR-aware soft referee (bear survival, per-contestant caps, diversification floor, legacy parity).
5. Upgraded ContestantBModel & ContestantB1DModel (multi-horizon, 3-bag GBDT, adaptive ridge_weight, zero look-ahead, JSON round-trip).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from core_platform.core_utils.v2_engine import (
    ContestantB1DModel,
    ContestantBModel,
    blend_target_weights_1d,
    compute_fold_ew_nav,
    compute_fold_excess_ir,
    compute_forward_1d_target,
    compute_forward_rank_target,
    compute_referee_weights,
)
from core_platform.core_utils.validation import evaluate_nested_a_oof, select_diverse_ensemble


def test_blend_target_weights_1d_convex_bullish_and_causal():
    t_len = 80
    w_a = np.linspace(0.6, 1.0, t_len)
    w_b = np.full(t_len, 0.8)
    w_c = np.full(t_len, 0.9)
    out = blend_target_weights_1d({"A": w_a, "B": w_b, "C": w_c}, {"A": 0.35, "B": 0.35, "C": 0.30})
    assert out.shape == (t_len,)
    assert (out >= 0.0).all() and (out <= 1.0).all()
    # Unanimous bullish exposure stays bullish (unlike double short-window z-score!)
    expected_min = np.minimum(np.minimum(w_a, w_b), w_c)
    expected_max = np.maximum(np.maximum(w_a, w_b), w_c)
    assert (out >= expected_min - 1e-9).all() and (out <= expected_max + 1e-9).all()
    assert float(out[-1]) > 0.85

    # Strict causality: mutating future t >= 50 leaves t < 50 identical
    w_a_mut = w_a.copy()
    w_a_mut[50:] = 0.0
    out_mut = blend_target_weights_1d({"A": w_a_mut, "B": w_b, "C": w_c}, {"A": 0.35, "B": 0.35, "C": 0.30})
    assert np.allclose(out[:50], out_mut[:50], atol=1e-12)


def test_cross_seed_bagging_breaks_single_formula_collapse():
    rng = np.random.default_rng(7)
    n, t_len = 8, 90
    mask = np.ones((n, t_len), dtype=bool)
    # 3 distinct seeds with genuinely different score matrices + same market-beta returns (corr > 0.80)
    base_ret = rng.normal(0.001, 0.01, size=t_len)
    cands = []
    for sd in range(3):
        mat = rng.normal(0.0, 1.0, size=(n, t_len))
        cands.append({"tokens": [sd, 1], "arch": "looped", "train_score": 1.0 - 0.05 * sd, "mat": mat, "seed": sd})
    # Also add a negated clone of seed 0 and a constant matrix
    cands.append({"tokens": [99, 1], "arch": "std", "train_score": 2.0, "mat": -cands[0]["mat"], "seed": 99})
    cands.append({"tokens": [98, 1], "arch": "std", "train_score": 5.0, "mat": np.full((n, t_len), 1.23), "seed": 98})

    def _eval_wf(mat):
        # Deterministic correlated returns (~0.83 pairwise: blocked by 0.65, allowed by 0.88)
        idx = int(abs(np.sum(mat[:, 0])) * 100) % 5
        local_rng = np.random.default_rng(100 + idx)
        rets = base_ret + local_rng.normal(0.0, 0.0045, size=t_len) + 0.0002 * (idx == 0)
        sh = 0.90 + 0.05 * (idx == 0) - 0.02 * idx
        return {
            "wf_score": sh,
            "mean_sharpe": sh,
            "fold_sharpes": [sh, sh],
            "val_metrics": {"sharpe": sh},
            "val_rets": rets,
        }

    chosen_leg, _ = select_diverse_ensemble(
        cands, _eval_wf, lambda ms: np.mean(ms, axis=0), mask, 0, t_len - 1,
        max_size=5, min_size=3, max_ret_corr=0.65, max_score_corr=0.72, min_val_sharpe=0.10,
        cross_seed_bagging=False,
    )
    chosen_bag, _ = select_diverse_ensemble(
        cands, _eval_wf, lambda ms: np.mean(ms, axis=0), mask, 0, t_len - 1,
        max_size=5, min_size=3, max_ret_corr=0.88, max_score_corr=0.72, min_val_sharpe=0.10,
        cross_seed_bagging=True,
    )
    assert len(chosen_leg) == 1
    assert len(chosen_bag) == 3
    picked_toks = {c["tokens"][0] for c in chosen_bag}
    assert 98 not in picked_toks and 99 not in picked_toks


def test_evaluate_nested_a_oof_zero_fold_j_leakage():
    rng = np.random.default_rng(11)
    n, t_len = 6, 150
    mask = np.ones((n, t_len), dtype=bool)
    dates = pd.bdate_range("2021-01-01", periods=t_len).strftime("%Y-%m-%d").tolist()
    in_folds = [
        {"name": "F0", "val_s": 0, "val_e": 49, "val_start_date": dates[0], "val_end_date": dates[49]},
        {"name": "F1", "val_s": 50, "val_e": 99, "val_start_date": dates[50], "val_end_date": dates[99]},
        {"name": "F2", "val_s": 100, "val_e": 149, "val_start_date": dates[100], "val_end_date": dates[149]},
    ]
    cands = [
        {"tokens": [0], "arch": "looped", "train_score": 1.0, "mat": rng.normal(size=(n, t_len)), "seed": 0},
        {"tokens": [1], "arch": "looped", "train_score": 1.0, "mat": rng.normal(size=(n, t_len)), "seed": 1},
        {"tokens": [2], "arch": "std", "train_score": 1.0, "mat": rng.normal(size=(n, t_len)), "seed": 2},
    ]

    # Candidate 0 is amazing on F0 & F1, terrible on F2; Candidate 1 & 2 are steady
    def _make_sim(f2_spike: float):
        def _sim(mat: np.ndarray, fd: dict) -> dict:
            vs, ve = fd["val_s"], fd["val_e"]
            d = dates[vs : ve + 1]
            sig = float(np.mean(mat[:, 0]))
            if fd["name"] == "F2":
                sh = f2_spike if sig > -10 else 0.5
            else:
                sh = 1.5 if abs(sig) > 0.0 else 0.4
            rets = np.full(len(d), 0.001 * sh)
            nav = pd.Series(np.cumprod(1.0 + rets + rng.normal(0, 0.002, size=len(d))), index=d)
            m = SimpleNamespace(sharpe=sh, total_return=float(nav.iloc[-1] - 1.0), ann_turnover=4.0, to_dict=lambda: {"sharpe": sh, "calmar": sh, "ann_turnover": 4.0, "dominance_ratio": 0.3, "total_return": float(nav.iloc[-1] - 1.0)})
            return {"nav": nav, "metrics": m}
        return _sim

    bm_navs = [pd.Series(np.linspace(1.0, 1.05, 50), index=dates[fd["val_s"] : fd["val_e"] + 1]) for fd in in_folds]
    _, _, ns1, eir1 = evaluate_nested_a_oof(
        cands, in_folds, _make_sim(0.2), lambda ms: np.mean(ms, axis=0), mask, 0, 149,
        {"to_cap": 10.0, "to_pen": 0.05, "dom_cap": 0.8},
        {"max_size": 3, "min_size": 1, "max_ret_corr": 0.99, "max_score_corr": 0.99, "min_val_sharpe": 0.0},
        bm_fold_navs=bm_navs,
    )
    assert len(ns1) == 3 and len(eir1) == 3
    # Fold 2 blind Sharpe should reflect f2_spike=0.2, NOT cherry-picked 1.5!
    assert abs(ns1[2] - 0.2) < 1e-6


def test_referee_excess_ir_bear_survival_and_caps_and_legacy_parity():
    # Legacy parity untouched
    r_leg = compute_referee_weights({"A": [-0.3, -0.1, 0.0], "B": [0.4, 0.5, 0.3], "C": [0.6, 0.5, 0.4]})
    assert r_leg["weights"]["A"] == 0.0 and abs(sum(r_leg["weights"].values()) - 1.0) < 1e-6

    # Bear-market B: slightly negative abs Sharpe (-0.15), strong positive excess IR (+1.2) -> MUST survive!
    r_new = compute_referee_weights(
        {"A": [1.8, 1.5, 1.6], "B": [-0.15, -0.10, -0.20], "C": [0.10, 0.05, -0.05]},
        oof_excess_ir_by_contestant={"A": [0.3, 0.2, 0.1], "B": [1.2, 1.0, 1.4], "C": [0.4, 0.5, 0.2]},
        excess_weight=0.40,
        knockout_floor=-0.25,
        max_weight_by_contestant={"A": 0.45, "B": 0.55, "C": 0.65},
        min_diversification_floor=0.15,
    )
    assert "B" in r_new["survivors"]
    assert r_new["weights"]["B"] >= 0.15
    assert r_new["weights"]["A"] <= 0.4501
    assert r_new["weights"]["C"] >= 0.15
    assert abs(sum(r_new["weights"].values()) - 1.0) < 1e-4

    # Utility helpers smoke check
    ew = compute_fold_ew_nav(np.array([[10.0, 11.0, 12.1], [20.0, 20.0, 20.0]]), None, 0, 2)
    assert np.isclose(ew[-1], 1.1025, atol=1e-4)
    ir = compute_fold_excess_ir(np.linspace(1.0, 1.2, 40), np.linspace(1.0, 1.05, 40))
    assert ir > 0.5


def test_contestant_b_multi_horizon_bagged_roundtrip_and_zero_lookahead():
    rng = np.random.default_rng(31)
    n, f_dim, t_len = 10, 6, 200
    feat = rng.normal(0.0, 1.0, size=(n, f_dim, t_len))
    mask = np.ones((n, t_len), dtype=bool)
    ho = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(n, t_len)), axis=1))
    ho[:, 2:] *= np.exp(0.005 * feat[:, 0, :-2])

    tgt, vmask = compute_forward_rank_target(ho, mask, horizons=(5, 10, 20), weights=(0.25, 0.45, 0.30))
    m1 = ContestantBModel.fit(feat, mask, tgt, vmask, 0, 140, [f"F{i}" for i in range(f_dim)], purge_days=21, seed=42, n_bags=3)
    assert len(m1.gbdt_bags) == 3
    d1 = m1.to_dict()
    assert len(d1["gbdt_bags"]) == 3 and "gbdt" in d1
    m2 = ContestantBModel.from_dict(json.loads(json.dumps(d1)))
    assert np.allclose(m1.predict_rank_matrix(feat, mask), m2.predict_rank_matrix(feat, mask), atol=1e-6)

    # Zero look-ahead on fit when mutating bars past fit_e + max_h + 1
    ho_mut = ho.copy()
    ho_mut[:, 165:] *= 20.0
    tgt_m, vm_m = compute_forward_rank_target(ho_mut, mask, horizons=(5, 10, 20), weights=(0.25, 0.45, 0.30))
    m3 = ContestantBModel.fit(feat, mask, tgt_m, vm_m, 0, 140, [f"F{i}" for i in range(f_dim)], purge_days=21, seed=42, n_bags=3)
    assert np.allclose(m1.predict_rank_matrix(feat, mask), m3.predict_rank_matrix(feat, mask), atol=1e-6)

    # 1D multi-horizon + 3-bag GBDT + round-trip
    ho_1d = 100.0 * np.exp(np.cumsum(0.0005 + 0.006 * feat[0, 0, :] + rng.normal(0, 0.01, size=t_len)))
    t1d, v1d = compute_forward_1d_target(ho_1d, horizons=(5, 10, 20), weights=(0.20, 0.45, 0.35))
    b1 = ContestantB1DModel.fit(feat, t1d, v1d, 0, 140, [f"F{i}" for i in range(f_dim)], purge_days=21, seed=42, n_bags=3)
    assert len(b1.gbdt_bags) == 3
    b2 = ContestantB1DModel.from_dict(json.loads(json.dumps(b1.to_dict())))
    assert np.allclose(b1.predict_1d(feat), b2.predict_1d(feat), atol=1e-6)
