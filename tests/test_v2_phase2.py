"""Unit & real-panel verification tests for V2 Phase 2 (all 7 remaining tracks + capped referee + 1D)."""
from __future__ import annotations

import json
from functools import partial

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.causal import assert_no_lookahead
from core_platform.core_utils.v2_engine import (
    ContestantB1DModel,
    blend_contestant_scores_1d,
    build_expanding_oos_schedule,
    compute_forward_1d_target,
    compute_prior_score_1b,
    compute_prior_score_2,
    compute_prior_score_4a,
    compute_prior_score_4b,
    compute_prior_score_4c,
    compute_prior_score_5a,
    compute_prior_score_5b,
    compute_referee_weights,
)
from core_platform.glossary import lookup_term
from core_platform.report_builder import build_offline_report_html


def test_referee_cap_and_stabilizer():
    # 2 survivors where A overwhelmingly dominates -> capped at 0.65, B gets 0.35
    r2 = compute_referee_weights(
        {"A": [3.0, 3.0, 3.0], "B": [0.2, 0.2, 0.2], "C": [-0.5, -0.5, -0.5]},
        max_weight=0.65,
    )
    assert r2["weights"]["A"] == 0.65
    assert r2["weights"]["B"] == 0.35
    assert r2["weights"]["C"] == 0.0
    assert abs(sum(r2["weights"].values()) - 1.0) < 1e-9

    # 3 survivors where A dominates -> A capped at 0.65, remaining 0.35 split between B & C
    r3 = compute_referee_weights(
        {"A": [4.0, 4.0, 4.0], "B": [0.3, 0.3, 0.3], "C": [0.2, 0.2, 0.2]},
        max_weight=0.65,
    )
    assert r3["weights"]["A"] <= 0.6501
    assert r3["weights"]["B"] > 0.0 and r3["weights"]["C"] > 0.0
    assert abs(sum(r3["weights"].values()) - 1.0) < 1e-9

    # Sole survivor != C while C >= c_soft_floor -> A capped at 0.65, C stabilizer at 0.35
    r_sole_stab = compute_referee_weights(
        {"A": [1.5, 1.4, 1.6], "B": [-0.4, -0.5, -0.3], "C": [-0.05, -0.04, -0.06]},
        max_weight=0.65,
        c_soft_floor=-0.10,
    )
    assert r_sole_stab["weights"] == {"A": 0.65, "B": 0.0, "C": 0.35}

    # Sole survivor != C while C < c_soft_floor -> A gets 1.0
    r_sole_pure = compute_referee_weights(
        {"A": [1.5, 1.4, 1.6], "B": [-0.4, -0.5, -0.3], "C": [-0.5, -0.6, -0.4]},
        max_weight=0.65,
        c_soft_floor=-0.10,
    )
    assert r_sole_pure["weights"] == {"A": 1.0, "B": 0.0, "C": 0.0}

    # All negative -> fallback 100% C
    r_all_neg = compute_referee_weights(
        {"A": [-0.5, -0.3], "B": [-0.2, -0.4], "C": [-0.1, -0.2]},
        max_weight=0.65,
    )
    assert r_all_neg["weights"] == {"A": 0.0, "B": 0.0, "C": 1.0}


def test_contestant_b_1d_zero_lookahead_and_json_roundtrip():
    rng = np.random.default_rng(7)
    t_len, f_dim = 500, 6
    feat = rng.normal(size=(1, f_dim, t_len))
    ret = 0.0005 + 0.008 * feat[0, 0, :] + 0.005 * np.tanh(feat[0, 1, :]) + rng.normal(0, 0.01, size=t_len)
    open_1d = 100.0 * np.cumprod(1.0 + np.clip(ret, -0.1, 0.1))
    tgt, valid = compute_forward_1d_target(open_1d, horizon=10)

    # Check forward target at t=400 does NOT change if bars >= 412 are mutated
    open_mut = open_1d.copy()
    open_mut[412:] *= 5.0
    tgt_mut, _ = compute_forward_1d_target(open_mut, horizon=10)
    assert np.allclose(tgt[:401], tgt_mut[:401])

    mb = ContestantB1DModel.fit(
        feat, tgt, valid, fit_s=0, fit_e=380,
        feature_names=[f"F{i}" for i in range(f_dim)],
        purge_days=12, seed=42,
    )
    p1 = mb.predict_1d(feat)
    mb_rt = ContestantB1DModel.from_dict(json.loads(json.dumps(mb.to_dict())))
    p2 = mb_rt.predict_1d(feat)
    assert p1.shape == (t_len,)
    assert np.allclose(p1, p2, atol=1e-6)
    assert np.std(p1) > 0.1

    # Blend 1D zero look-ahead check
    b1 = blend_contestant_scores_1d({"A": p1, "B": feat[0, 0], "C": feat[0, 1]}, {"A": 0.4, "B": 0.3, "C": 0.3})
    p1_mut = p1.copy()
    p1_mut[350:] += 99.0
    b2 = blend_contestant_scores_1d({"A": p1_mut, "B": feat[0, 0], "C": feat[0, 1]}, {"A": 0.4, "B": 0.3, "C": 0.3})
    assert np.allclose(b1[:350], b2[:350], atol=1e-10)


def test_macro_interaction_non_constant_and_all_7_priors_and_no_lookahead():
    from tracks.all_weather.data_fetcher import load_aligned_panel as load_5b
    from tracks.all_weather.factors_ops import FEATURE_NAMES_5B, compute_features_5b
    from tracks.all_weather.train import _build_raw_tensors as raw_5b
    from tracks.bond_duration.data_fetcher import load_aligned_panel as load_4a
    from tracks.bond_duration.factors_ops import FEATURE_NAMES_4A, compute_features_4a
    from tracks.bond_duration.train import _build_raw_tensors as raw_4a
    from tracks.cb_enhance.data_fetcher import load_aligned_panel as load_4b
    from tracks.cb_enhance.factors_ops import FEATURE_NAMES_4B, compute_features_4b
    from tracks.cb_enhance.train import _build_raw_tensors as raw_4b
    from tracks.etf_sector_cn.data_fetcher import load_aligned_panel as load_1b
    from tracks.etf_sector_cn.factors_ops import FEATURE_NAMES, compute_features_1b
    from tracks.etf_sector_cn.train import _build_raw_tensors as raw_1b, _sector_only_mask
    from tracks.fund_dca.data_fetcher import load_aligned_panel as load_4c
    from tracks.fund_dca.factors_ops import FEATURE_NAMES_4C, compute_features_4c
    from tracks.fund_dca.train import _build_raw_tensors as raw_4c
    from tracks.gold_macro.data_fetcher import load_aligned_panel as load_2
    from tracks.gold_macro.factors_ops import FEATURE_NAMES_2, compute_features_2
    from tracks.gold_macro.train import _build_raw_tensors as raw_2
    from tracks.us_hk_etf.data_fetcher import load_aligned_panel as load_5a
    from tracks.us_hk_etf.factors_ops import FEATURE_NAMES_5A, compute_features_5a
    from tracks.us_hk_etf.train import _build_raw_tensors as raw_5a, _risky_only_mask

    # 1B
    p1b = load_1b(offline_only=True)
    r1b, m1b = raw_1b(p1b)
    fn1b = partial(compute_features_1b, benchmark_idx=p1b["codes"].index(p1b["cfg"]["benchmark_code"]), sector_count=len(p1b["cfg"]["sector_codes"]))
    assert assert_no_lookahead(fn1b, r1b, m1b, check_idx=700, atol=1e-5)["passed"]
    f1b = fn1b(r1b, m1b).numpy()
    pr1b = compute_prior_score_1b(f1b, _sector_only_mask(p1b), FEATURE_NAMES)
    assert np.isfinite(pr1b).all() and (pr1b >= 0.0).all() and (pr1b <= 1.0).all() and np.std(pr1b[:, -10:]) > 0.05

    # 2
    p2 = load_2(offline_only=True)
    r2, m2 = raw_2(p2)
    assert assert_no_lookahead(compute_features_2, r2, m2, check_idx=800, atol=1e-5)["passed"]
    f2 = compute_features_2(r2, m2).numpy()
    pr2 = compute_prior_score_2(f2, FEATURE_NAMES_2)
    assert pr2.shape == (len(p2["dates"]),) and np.isfinite(pr2).all() and np.std(pr2) > 0.1

    # 4A + macro broadcast interaction check (EQUITY_SEESAW_20, DURATION_SPREAD_20)
    p4a = load_4a(offline_only=True)
    r4a, m4a = raw_4a(p4a)
    fn4a = partial(compute_features_4a, long_idx=p4a["codes"].index(p4a["cfg"]["long_ref_code"]), cash_idx=p4a["codes"].index(p4a["cfg"]["harbor_cash_code"]))
    assert assert_no_lookahead(fn4a, r4a, m4a, check_idx=600, atol=1e-5)["passed"]
    f4a = fn4a(r4a, m4a).numpy()
    m4a_np = p4a["tradable_mask"]
    for f_name in ("EQUITY_SEESAW_20", "DURATION_SPREAD_20"):
        fi = FEATURE_NAMES_4A.index(f_name)
        stds = [float(np.std(f4a[m4a_np[:, t], fi, t])) for t in range(400, f4a.shape[2], 20) if int(m4a_np[:, t].sum()) >= 4]
        assert stds and np.median(stds) > 0.1, f"4A {f_name} collapsed cross-sectionally: {stds[:5]}"
    pr4a = compute_prior_score_4a(f4a, m4a_np, FEATURE_NAMES_4A)
    assert np.isfinite(pr4a).all() and (pr4a >= 0.0).all() and (pr4a <= 1.0).all()

    # 4B + short-history OOS schedule check
    p4b = load_4b(offline_only=True)
    r4b, m4b = raw_4b(p4b)
    assert assert_no_lookahead(compute_features_4b, r4b, m4b, check_idx=min(900, len(p4b["dates"]) - 50), atol=1e-5)["passed"]
    f4b = compute_features_4b(r4b, m4b).numpy()
    pr4b = compute_prior_score_4b(f4b, p4b["tradable_mask"], FEATURE_NAMES_4B)
    assert np.isfinite(pr4b).all() and (pr4b >= 0.0).all() and (pr4b <= 1.0).all()
    sched_4b = build_expanding_oos_schedule(p4b["dates"], p4b["cfg"]["splits"]["train_start"], oos_years=(2024, 2025, 2026), purge_days=21, n_internal_folds=3, min_internal_train_bars=90)
    assert [s["year"] for s in sched_4b] == [2024, 2025, 2026]

    # 4C
    p4c = load_4c(offline_only=True)
    r4c, m4c = raw_4c(p4c)
    assert assert_no_lookahead(compute_features_4c, r4c, m4c, check_idx=700, atol=1e-5)["passed"]
    f4c = compute_features_4c(r4c, m4c).numpy()
    pr4c = compute_prior_score_4c(f4c, p4c["tradable_mask"], FEATURE_NAMES_4C)
    assert np.isfinite(pr4c).all() and (pr4c >= 0.0).all() and (pr4c <= 1.0).all()

    # 5A + macro broadcast interaction check (VIX_LEVEL, VIX_CHG_5, YIELD_SPREAD)
    p5a = load_5a(offline_only=True)
    r5a, m5a = raw_5a(p5a)
    assert assert_no_lookahead(compute_features_5a, r5a, m5a, check_idx=800, atol=1e-5)["passed"]
    f5a = compute_features_5a(r5a, m5a).numpy()
    m5a_np = p5a["tradable_mask"]
    for f_name in ("VIX_LEVEL", "VIX_CHG_5", "YIELD_SPREAD"):
        fi = FEATURE_NAMES_5A.index(f_name)
        stds = [float(np.std(f5a[m5a_np[:, t], fi, t])) for t in range(400, f5a.shape[2], 20) if int(m5a_np[:, t].sum()) >= 4]
        assert stds and np.median(stds) > 0.1, f"5A {f_name} collapsed cross-sectionally: {stds[:5]}"
    pr5a = compute_prior_score_5a(f5a, _risky_only_mask(p5a), FEATURE_NAMES_5A)
    assert np.isfinite(pr5a).all() and (pr5a >= 0.0).all() and (pr5a <= 1.0).all()

    # 5B
    p5b = load_5b(offline_only=True)
    r5b, m5b = raw_5b(p5b)
    fn5b = partial(compute_features_5b, eq_idx=p5b["codes"].index(p5b["cfg"]["equity_ref_code"]))
    assert assert_no_lookahead(fn5b, r5b, m5b, check_idx=700, atol=1e-5)["passed"]
    f5b = fn5b(r5b, m5b).numpy()
    pr5b = compute_prior_score_5b(f5b, p5b["tradable_mask"], FEATURE_NAMES_5B)
    assert np.isfinite(pr5b).all() and (pr5b >= 0.0).all() and (pr5b <= 1.0).all()


def test_staggered_biweekly_parity_1b_4b_5a():
    from tracks.cb_enhance.backtest import simulate_cb_portfolio
    from tracks.cb_enhance.data_fetcher import load_aligned_panel as load_4b
    from tracks.etf_sector_cn.backtest import simulate_sector_rotation
    from tracks.etf_sector_cn.data_fetcher import load_aligned_panel as load_1b
    from tracks.us_hk_etf.backtest import simulate_us_rotation
    from tracks.us_hk_etf.data_fetcher import load_aligned_panel as load_5a

    rng = np.random.default_rng(123)

    p1b = load_1b(offline_only=True)
    s1b = rng.normal(size=(len(p1b["codes"]), len(p1b["dates"])))
    st_1b = simulate_sector_rotation(s1b, p1b, 1000, 1180, rebalance_freq="staggered_biweekly")
    p0_1b = simulate_sector_rotation(s1b, p1b, 1000, 1180, rebalance_freq="biweekly", phase_offset=0)
    p1_1b = simulate_sector_rotation(s1b, p1b, 1000, 1180, rebalance_freq="biweekly", phase_offset=1)
    assert np.isfinite(st_1b["metrics"].sharpe)
    assert min(p0_1b["metrics"].total_return, p1_1b["metrics"].total_return) - 0.03 <= st_1b["metrics"].total_return <= max(p0_1b["metrics"].total_return, p1_1b["metrics"].total_return) + 0.03

    p4b = load_4b(offline_only=True)
    s4b = rng.normal(size=(len(p4b["codes"]), len(p4b["dates"])))
    st_4b = simulate_cb_portfolio(s4b, p4b, 800, 960, rebalance_freq="staggered_biweekly")
    assert np.isfinite(st_4b["metrics"].sharpe) and len(st_4b["nav"]) == 161

    p5a = load_5a(offline_only=True)
    s5a = rng.normal(size=(len(p5a["codes"]), len(p5a["dates"])))
    st_5a = simulate_us_rotation(s5a, p5a, 1200, 1380, rebalance_freq="staggered_biweekly")
    assert np.isfinite(st_5a["metrics"].sharpe) and len(st_5a["nav"]) == 181


def test_glossary_and_report_v2_card():
    assert lookup_term("v2_referee") is not None
    assert lookup_term("staggered_rebal") is not None

    dummy_m = {
        "label": "AlphaGPT-V2三选手", "total_return": 0.25, "ann_return": 0.08, "ann_vol": 0.10,
        "sharpe": 0.80, "sortino": 1.10, "max_drawdown": -0.06, "calmar": 1.33,
        "ann_turnover": 5.0, "dominance_ratio": 0.45, "yearly_returns": {"2024": 0.10, "2025": 0.12},
    }
    nav_df = pd.DataFrame({"date": ["2023-01-03", "2024-01-03", "2025-01-03"], "nav_AlphaGPT-V2三选手": [1.0, 1.1, 1.25]})
    audit = {
        "snapshot_integrity_passed": True,
        "lookahead_test": {"passed": True, "max_diff_mutated_future": 0.0},
        "v2_referee_live": {
            "weights": {"A": 0.35, "B": 0.30, "C": 0.35},
            "oof_mean_sharpes": {"A": 0.7, "B": 0.6, "C": 0.8},
            "explanation_cn": "裁判保守软加权测试说明。",
        },
        "v2_contestants_oos_test": {"V2_blend": dummy_m, "A_rl_short": dummy_m, "B_ridge_gbdt": dummy_m, "C_prior_same_shell": dummy_m},
        "v2_referee_history": [{"oos_year": 2024, "fit_end_date": "2023-12-01", "weights": {"A": 0.3, "B": 0.3, "C": 0.4}, "oof_mean_sharpes": {"A": 0.5, "B": 0.5, "C": 0.6}, "ensemble_a_size": 3}],
        "phase_robustness": {"biweekly_phase0_ret": 0.22, "biweekly_phase0_sharpe": 0.75, "biweekly_phase1_ret": 0.18, "biweekly_phase1_sharpe": 0.62, "phase_return_spread": 0.04, "staggered_ret": 0.20, "staggered_sharpe": 0.70},
    }
    html_out = build_offline_report_html(
        track_name="测试专线", run_meta={"run_id": "test_v2", "snapshot_id": "snap", "seed": 42, "winning_arch": "looped×1", "snapshot_sha256": "abc" * 10, "strategy_summary": "test", "total_cost_rate": 0.0003},
        audit_checks=audit, ensemble_formulas=[], nav_df=nav_df,
        metrics_by_split={"train": [dummy_m], "val": [dummy_m], "test": [dummy_m], "full": [dummy_m]},
        trades_df=pd.DataFrame(), split_dates={"val_start": "2023-06-01", "train_end": "2023-05-31", "val_end": "2023-12-31", "test_start": "2024-01-01"},
    )
    assert "三选手同台竞技与轻量数学裁判配权明细" in html_out
    assert "双周调仓相位防撞运气检验" in html_out
    assert "裁判保守软加权测试说明。" in html_out
