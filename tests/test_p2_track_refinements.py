"""Unit tests for P2 track-specific structural refinements (zero look-ahead, backward-compat)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.v2_engine import (
    compute_prior_score_1b,
    compute_prior_score_4b,
    compute_referee_weights,
)
from tracks.bond_duration.backtest import batch_score_bond_tensor, compute_target_weights_4a
from tracks.etf_sector_cn.backtest import batch_score_1b_tensor
from tracks.etf_sector_cn.factors_ops import FEATURE_NAMES as FEATURE_NAMES_1B
from tracks.cb_enhance.factors_ops import FEATURE_NAMES_4B
from tracks.fund_dca.backtest import (
    batch_score_fund_tensor,
    compute_core_tilt_weights_4c,
    simulate_fund_rotation,
)


def test_referee_single_dip_survival_and_legacy_parity():
    # Positive mean Sharpe & positive eIR with 1 sharp pullback fold must survive soft knockout (-0.25)
    r_soft = compute_referee_weights(
        {"A": [1.8, 1.6, -1.75], "B": [0.9, 0.8, 0.7], "C": [-0.5, -0.4, -0.3]},
        oof_excess_ir_by_contestant={"A": [0.3, 0.2, 0.1], "B": [0.2, 0.1, 0.2], "C": [-0.4, -0.5, -0.3]},
        excess_weight=0.40,
        knockout_floor=-0.25,
        max_weight_by_contestant={"A": 0.45, "B": 0.55, "C": 0.65},
        min_diversification_floor=0.15,
    )
    assert "A" in r_soft["survivors"]
    assert "B" in r_soft["survivors"]
    assert "C" not in r_soft["survivors"]
    assert r_soft["weights"]["A"] >= 0.15
    assert r_soft["weights"]["C"] == 0.0
    assert abs(sum(r_soft["weights"].values()) - 1.0) < 1e-4

    # Strict legacy mode (knockout_floor=0.0) stays identical
    r_leg = compute_referee_weights(
        {"A": [0.5, 0.5, -1.9], "B": [0.6, 0.5, 0.4], "C": [0.4, 0.4, 0.3]},
        knockout_floor=0.0,
    )
    assert "A" not in r_leg["survivors"]
    assert r_leg["weights"]["A"] == 0.0


def test_4a_risky_codes_excludes_cash_and_preserves_legacy_tie_breaking():
    codes = ["B0", "B1", "B2", "511360.SH", "511880.SH"]
    dates = pd.bdate_range("2024-01-01", periods=60).strftime("%Y-%m-%d").tolist()
    px = np.ones((5, 60))
    panel_with_risky = {
        "cfg": {
            "risky_codes": ["B0", "B1", "B2", "511360.SH"],
            "harbor_short_code": "511360.SH",
            "harbor_cash_code": "511880.SH",
            "rules": {"vol_spike_ratio": 2.2, "buy_fee_rate": 0.00005, "slippage_rate": 0.00005, "min_hold_days": 10, "top_k": 2},
        },
        "codes": codes, "dates": dates,
        "hfq_open": pd.DataFrame(px.T, index=dates, columns=codes),
        "hfq_close": pd.DataFrame(px.T, index=dates, columns=codes),
        "tradable_mask": np.ones((5, 60), dtype=bool),
    }
    # Give pure cash 511880.SH the highest score -> MUST still get 0.0 weight when risky_codes is set
    scores = np.array([1.0, 2.0, 0.5, 0.1, 99.0])
    w, ranked_info, _ = compute_target_weights_4a(scores, panel_with_risky, 50, held_set=set(), top_k=2, buffer_rank=3, vol_shield=False)
    assert w[4] == 0.0
    assert np.isclose(w[0], 0.5) and np.isclose(w[1], 0.5)
    assert all(codes[i] != "511880.SH" for i, _, _ in ranked_info)

    # Batched GPU scorer also runs cleanly with risky_codes
    sc_b = torch.tensor(scores, dtype=torch.float32).view(1, 5, 1).expand(2, 5, 60).clone()
    bs = batch_score_bond_tensor(sc_b, panel_with_risky, 0, 59)
    assert bs.shape == (2,) and torch.isfinite(bs).all()

    # Without risky_codes, legacy tie-breaking keeps exact equal 0.20 weights
    panel_legacy = {
        **panel_with_risky,
        "cfg": {"harbor_short_code": "511360.SH", "harbor_cash_code": "511880.SH", "rules": {"vol_spike_ratio": 2.2}},
    }
    w_leg, _, _ = compute_target_weights_4a(np.zeros(5), panel_legacy, 50, held_set=set(), top_k=2, buffer_rank=3, vol_shield=False)
    assert np.allclose(w_leg, np.full(5, 0.20), atol=1e-6)


def test_4c_core_tilt_causal_fee_guard_and_pending_queue():
    dates = pd.bdate_range("2025-01-02", periods=90).strftime("%Y-%m-%d").tolist()
    codes = ["A0", "A1", "C0", "C1"]
    t_len = len(dates)
    rng = np.random.default_rng(17)
    # Identical volatility series so monotonic score check is exact
    base_rets = rng.normal(0.0005, 0.008, size=t_len)
    hc = np.tile(np.cumprod(1.0 + base_rets), (4, 1))
    panel = {
        "cfg": {
            "equity_ref_code": "A0", "bond_ref_code": "C0",
            "rules": {"buy_fee_rate": 0.0, "initial_capital": 100000.0, "limited_buy_weight_cap": 0.25},
        },
        "codes": codes, "names": {c: c for c in codes}, "dates": dates,
        "hfq_close": pd.DataFrame(hc.T, index=dates, columns=codes),
        "raw_close": pd.DataFrame(hc.T, index=dates, columns=codes),
        "tradable_mask": np.ones((4, t_len), dtype=bool),
        "can_buy": np.ones((4, t_len), dtype=bool),
        "buy_limited": np.zeros((4, t_len), dtype=bool),
        "can_sell": np.ones((4, t_len), dtype=bool),
        "buy_fee_by_code": {"A0": 0.0, "A1": 0.0, "C0": 0.0, "C1": 0.0},
        "sell_fee_lt_1y_by_code": {"A0": 0.005, "A1": 0.005, "C0": 0.0, "C1": 0.0},
    }
    sc_col = np.array([4.0, 2.0, 3.0, 1.0])
    w, order = compute_core_tilt_weights_4c(sc_col, panel, 60)
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert order == [0, 2, 1, 3]
    assert w[0] > w[2] > w[1] > w[3] > 0.0

    # Strict causality: mutate future prices after t=60 -> weights at t=60 unchanged
    panel_mut = {**panel, "hfq_close": panel["hfq_close"].copy()}
    panel_mut["hfq_close"].iloc[61:] *= 5.0
    w_mut, _ = compute_core_tilt_weights_4c(sc_col, panel_mut, 60)
    assert np.allclose(w, w_mut, atol=1e-12)

    # <1y A-class 14% guard: small 8.3% rank drop (rank 1 -> 2 out of 4) must NOT trigger 0.50% redemption fee!
    sc_small = np.tile(np.array([[3.0], [2.0], [2.5], [1.5]]), (1, t_len))
    sc_small[:, 25:] = np.array([[2.5], [2.0], [3.0], [1.5]])  # 37.5% -> 29.2% (-8.3% < 14%)
    res_small = simulate_fund_rotation(sc_small, panel, 0, t_len - 1, weighting="core_tilt", record_trades=True)
    a0_small_sells = [tr for tr in res_small["trades"] if tr["code"] == "A0" and tr["side"] == "SELL"]
    assert len(a0_small_sells) == 0, f"Small 8.3% drift triggered <1y A-class sell! {a0_small_sells}"

    # Larger 16.7% rank drop (rank 1 -> 3 out of 4) exceeds 14% guard -> allowed after >=30d lock
    sc_big = np.tile(np.array([[3.0], [2.0], [2.5], [1.5]]), (1, t_len))
    sc_big[:, 25:] = np.array([[2.0], [3.0], [2.5], [1.5]])  # 37.5% -> 20.8% (-16.7% > 14%)
    res_big = simulate_fund_rotation(sc_big, panel, 0, t_len - 1, weighting="core_tilt", record_trades=True)
    a0_big_sells = [tr for tr in res_big["trades"] if tr["code"] == "A0" and tr["side"] == "SELL"]
    assert len(a0_big_sells) >= 1, "Expected large 16.7% drop to rebalance after 30d lock"

    # Pending cash queue preserved when a fund is temporarily closed during core_tilt
    can_buy_q = np.ones((4, t_len), dtype=bool)
    can_buy_q[1, :15] = False  # A1 closed at init, reopens later
    panel_q = {**panel, "can_buy": can_buy_q}
    res_q = simulate_fund_rotation(sc_small, panel_q, 0, t_len - 1, weighting="core_tilt", record_trades=True)
    a1_buys = [tr for tr in res_q["trades"] if tr["code"] == "A1" and tr["side"] == "BUY"]
    assert len(a1_buys) >= 1, f"Pending cash dropped when A1 reopened! {res_q['trades']}"

    # Pure-PyTorch batch_score_fund_tensor(weighting="core_tilt") runs cleanly and finite
    sc_b = torch.tensor(sc_big, dtype=torch.float32).unsqueeze(0).expand(2, 4, t_len).clone()
    bf = batch_score_fund_tensor(sc_b, panel, 0, t_len - 1, weighting="core_tilt")
    assert bf.shape == (2,) and torch.isfinite(bf).all()


def test_4b_and_1b_upgraded_priors_bounded_and_causal():
    rng = np.random.default_rng(43)
    n, t_len = 10, 80
    mask = np.ones((n, t_len), dtype=bool)

    f4b = rng.normal(0.0, 1.0, size=(n, len(FEATURE_NAMES_4B), t_len))
    p4b = compute_prior_score_4b(f4b, mask, FEATURE_NAMES_4B)
    assert np.isfinite(p4b).all() and p4b.min() >= 0.0 and p4b.max() <= 1.0
    f4b_mut = f4b.copy()
    f4b_mut[:, :, 45:] *= -5.0
    p4b_mut = compute_prior_score_4b(f4b_mut, mask, FEATURE_NAMES_4B)
    assert np.allclose(p4b[:, :45], p4b_mut[:, :45], atol=1e-12)

    f1b = rng.normal(0.0, 1.0, size=(n, len(FEATURE_NAMES_1B), t_len))
    p1b = compute_prior_score_1b(f1b, mask, FEATURE_NAMES_1B)
    assert np.isfinite(p1b).all() and p1b.min() >= 0.0 and p1b.max() <= 1.0
    f1b_mut = f1b.copy()
    f1b_mut[:, :, 45:] *= -5.0
    p1b_mut = compute_prior_score_1b(f1b_mut, mask, FEATURE_NAMES_1B)
    assert np.allclose(p1b[:, :45], p1b_mut[:, :45], atol=1e-12)

    # Also verify batch_score_1b_tensor accepts explicit top_k / buffer_rank overrides
    dates = pd.bdate_range("2024-01-01", periods=t_len).strftime("%Y-%m-%d").tolist()
    codes = [f"S{i}" for i in range(6)] + ["BM", "CASH"]
    px = np.full((8, t_len), 10.0)
    panel_1b = {
        "cfg": {
            "sector_codes": codes[:6], "benchmark_code": "BM", "harbor_cash_code": "CASH",
            "rules": {"top_k": 3, "buffer_rank": 5, "use_market_switch": False, "regime_ma_window": 60, "breadth_ma_window": 20, "buy_fee_rate": 0.0002, "slippage_rate": 0.0001},
            "training": {"dominance_limit": 0.70},
        },
        "codes": codes, "names": {c: c for c in codes}, "dates": dates,
        "hfq_open": pd.DataFrame(px.T, index=dates, columns=codes),
        "hfq_close": pd.DataFrame(px.T, index=dates, columns=codes),
        "raw_open": pd.DataFrame(px.T, index=dates, columns=codes),
        "tradable_mask": np.ones((8, t_len), dtype=bool),
    }
    sc1b = torch.randn((2, 8, t_len))
    b1b = batch_score_1b_tensor(sc1b, panel_1b, 0, t_len - 1, rebalance_freq="staggered_biweekly", top_k=4, buffer_rank=6)
    assert b1b.shape == (2,) and torch.isfinite(b1b).all()
