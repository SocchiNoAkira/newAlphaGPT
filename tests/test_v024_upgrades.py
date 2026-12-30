"""Unit tests for v0.2.4 quant core upgrades:
1. Track 4A cash baseline directly tracks 511880.SH money market (not excluded->30Y bond fallback).
2. Referee underperform_c_margin removes forced 15% floor on lagging contestants while preserving legacy parity.
3. Leak-free Stage-2 Contestant A enrichment (`enrich_fresh_contestant_a`) adds diverse positive-OOS formulas & blocks clones.
4. Track 1B causal sector MA60 shield + optional category cap + GPU scorer parity.
5. Track 5A causal Treasury rate-spike shield for duration bonds (TLT/IEF) + GPU scorer parity.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.v2_engine import compute_referee_weights
from core_platform.core_utils.validation import enrich_fresh_contestant_a
from tracks.bond_duration.backtest import batch_score_bond_tensor, compute_baselines as compute_4a_baselines
from tracks.etf_sector_cn.backtest import batch_score_1b_tensor, compute_target_weights_1b, simulate_sector_rotation
from tracks.us_hk_etf.backtest import batch_score_us_tensor, compute_target_weights_5a, simulate_us_rotation


def test_4a_cash_baseline_tracks_money_market_not_30y_bond():
    codes = ["511090.SH", "511260.SH", "511360.SH", "511880.SH"]
    dates = pd.bdate_range("2024-01-02", periods=80).strftime("%Y-%m-%d").tolist()
    t_len = len(dates)
    px = np.ones((4, t_len), dtype=np.float64) * 100.0
    # 30Y bond surges +25% with big volatility, cash grows steadily +1%
    px[0] = 100.0 * np.exp(np.linspace(0.0, 0.25, t_len) + 0.04 * np.sin(np.arange(t_len) / 3.0))
    px[1] = 100.0 * np.exp(np.linspace(0.0, 0.10, t_len))
    px[2] = 100.0 * np.exp(np.linspace(0.0, 0.03, t_len))
    px[3] = 100.0 * np.exp(np.linspace(0.0, 0.01, t_len))
    panel = {
        "cfg": {
            "risky_codes": ["511090.SH", "511260.SH", "511360.SH"],
            "harbor_short_code": "511360.SH",
            "harbor_cash_code": "511880.SH",
            "rules": {"vol_spike_ratio": 2.2, "buy_fee_rate": 0.00005, "slippage_rate": 0.00005, "min_hold_days": 20, "top_k": 2, "initial_capital": 100000.0},
        },
        "codes": codes, "names": {c: c for c in codes}, "dates": dates,
        "hfq_open": pd.DataFrame(px.T, index=dates, columns=codes),
        "hfq_close": pd.DataFrame(px.T, index=dates, columns=codes),
        "raw_open": pd.DataFrame(px.T, index=dates, columns=codes),
        "tradable_mask": np.ones((4, t_len), dtype=bool),
    }
    bls = compute_4a_baselines(panel, 0, t_len - 1)
    cash_m = bls["cash"]["metrics"]
    assert abs(cash_m.total_return - (px[3, -1] / px[3, 0] - 1.0)) < 1e-4
    assert cash_m.max_drawdown < 0.005

    # GPU scorer accepts explicit min_hold_days=30
    sc_b = torch.randn((3, 4, t_len), dtype=torch.float32)
    out = batch_score_bond_tensor(sc_b, panel, 0, t_len - 1, min_hold_days=30)
    assert out.shape == (3,) and torch.isfinite(out).all()


def test_referee_underperform_c_margin_mutes_lagging_contestant_and_keeps_legacy_parity():
    # Severe lag vs strong C (A=0.02, B=0.70, C=0.90) -> A knocked out (0%), B+C share 100%
    r_sev = compute_referee_weights(
        {"A": [0.02, 0.03, 0.01], "B": [0.70, 0.72, 0.68], "C": [0.90, 0.88, 0.92]},
        oof_excess_ir_by_contestant={"A": [-0.1, -0.1, -0.1], "B": [0.3, 0.2, 0.3], "C": [0.4, 0.4, 0.5]},
        excess_weight=0.40, knockout_floor=-0.25,
        max_weight_by_contestant={"A": 0.45, "B": 0.55, "C": 0.65}, min_diversification_floor=0.15,
        underperform_c_margin=0.35,
    )
    assert r_sev["weights"]["A"] == 0.0
    assert abs(sum(r_sev["weights"].values()) - 1.0) < 1e-4

    # Moderate lag (A=0.45 vs C=0.90 -> gap=0.45 > 0.35, <= 0.525) -> loses 15% floor and capped <= 10%
    r_mod = compute_referee_weights(
        {"A": [0.45, 0.45, 0.45], "B": [0.80, 0.80, 0.80], "C": [0.90, 0.90, 0.90]},
        oof_excess_ir_by_contestant={"A": [0.1, 0.1, 0.1], "B": [0.3, 0.3, 0.3], "C": [0.4, 0.4, 0.4]},
        excess_weight=0.40, knockout_floor=-0.25,
        max_weight_by_contestant={"A": 0.45, "B": 0.55, "C": 0.65}, min_diversification_floor=0.15,
        underperform_c_margin=0.35,
    )
    assert r_mod["weights"]["A"] <= 0.1001
    assert abs(sum(r_mod["weights"].values()) - 1.0) < 1e-4

    # Without underperform_c_margin, legacy 15% floor stays active
    r_leg = compute_referee_weights(
        {"A": [0.45, 0.45, 0.45], "B": [0.80, 0.80, 0.80], "C": [0.90, 0.90, 0.90]},
        oof_excess_ir_by_contestant={"A": [0.1, 0.1, 0.1], "B": [0.3, 0.3, 0.3], "C": [0.4, 0.4, 0.4]},
        excess_weight=0.40, knockout_floor=-0.25,
        max_weight_by_contestant={"A": 0.45, "B": 0.55, "C": 0.65}, min_diversification_floor=0.15,
    )
    assert r_leg["weights"]["A"] >= 0.15


def test_enrich_fresh_contestant_a_adds_diverse_positive_oos_and_blocks_clones():
    rng = np.random.default_rng(23)
    n, t_len = 6, 120
    mask = np.ones((n, t_len), dtype=bool)
    last_fold = {"name": "IN-2023", "val_s": 60, "val_e": 119}

    m0 = rng.normal(0.0, 1.0, size=(n, t_len))
    m_fresh_good = rng.normal(0.0, 1.0, size=(n, t_len))
    m_fresh_bad = rng.normal(0.0, 1.0, size=(n, t_len))
    # Distinct fingerprint at [0, 60] so mock simulator knows which candidate is scored
    m0[0, 60] = 1.0
    m_fresh_good[0, 60] = 3.0
    m_fresh_bad[0, 60] = -5.0

    chosen_s1 = [{"tokens": [1, 2], "arch": "looped+LoRD", "train_score": 1.0, "mat": m0, "val_metrics": {"sharpe": 0.5}}]
    fresh_cands = [
        {"tokens": [1, 2], "arch": "looped+LoRD", "train_score": 2.0, "mat": m0},            # exact token dup -> blocked
        {"tokens": [9, 9], "arch": "standard", "train_score": 2.5, "mat": -m0},              # negated clone -> blocked
        {"tokens": [3, 4], "arch": "standard", "train_score": 1.8, "mat": m_fresh_good},     # genuine diverse winner -> added
        {"tokens": [5, 6], "arch": "standard", "train_score": 1.9, "mat": m_fresh_bad},      # negative OOS sharpe -> blocked
    ]

    def _mock_sim(mat: np.ndarray, fd: dict):
        v = float(mat[0, fd["val_s"]])
        sh = 1.2 if v > 1.5 else (-0.4 if v < -2.0 else 0.6)
        m = SimpleNamespace(sharpe=sh, to_dict=lambda: {"sharpe": sh})
        return {"metrics": m}

    merged = enrich_fresh_contestant_a(
        chosen_s1, fresh_cands, last_fold, _mock_sim, lambda ms: np.mean(ms, axis=0), mask,
        max_total=5, max_fresh_add=2, max_score_corr=0.72, min_fresh_sharpe=0.10,
    )
    toks = [tuple(x["tokens"]) for x in merged]
    assert (1, 2) in toks
    assert (3, 4) in toks
    assert (9, 9) not in toks and (5, 6) not in toks
    assert len(merged) == 2


def test_1b_ma60_shield_and_category_cap_causal_and_gpu_parity():
    codes = ["S1", "S2", "S3", "510300.SH", "511880.SH"]
    dates = pd.bdate_range("2024-01-02", periods=90).strftime("%Y-%m-%d").tolist()
    t_len = len(dates)
    px = np.ones((5, t_len), dtype=np.float64) * 10.0
    # Market & S2/S3 in uptrend; S1 drops sharply below MA60 at bar 70
    px[1] = np.linspace(10.0, 14.0, t_len)
    px[2] = np.linspace(10.0, 13.0, t_len)
    px[3] = np.linspace(10.0, 13.5, t_len)
    px[0] = np.linspace(12.0, 12.0, t_len)
    px[0, 65:] = 8.0
    panel = {
        "cfg": {
            "benchmark_code": "510300.SH",
            "sector_codes": ["S1", "S2", "S3"],
            "harbor_cash_code": "511880.SH",
            "rules": {
                "top_k": 2, "buffer_rank": 3, "max_per_category": 1, "sector_ma60_shield": True,
                "use_market_switch": True, "regime_ma_window": 60, "breadth_ma_window": 20,
                "buy_fee_rate": 0.0002, "sell_fee_rate": 0.0002, "slippage_rate": 0.0001, "initial_capital": 100000.0,
            },
            "training": {"dominance_limit": 0.70},
        },
        "codes": codes, "names": {c: c for c in codes},
        "categories": {"S1": "科技", "S2": "科技", "S3": "周期", "510300.SH": "基准", "511880.SH": "现金"},
        "dates": dates,
        "hfq_open": pd.DataFrame(px.T, index=dates, columns=codes),
        "hfq_close": pd.DataFrame(px.T, index=dates, columns=codes),
        "raw_open": pd.DataFrame(px.T, index=dates, columns=codes),
        "tradable_mask": np.ones((5, t_len), dtype=bool),
    }
    # Score order: S1 > S2 > S3. Category cap=1 picks S1 (科技) + S3 (周期); MA60 shield redirects S1 to cash!
    sc = np.array([3.0, 2.0, 1.0, 0.0, 0.0])
    w, _, _, _, _ = compute_target_weights_1b(sc, panel, 75, top_k=2, buffer_rank=3)
    assert w[0] == 0.0  # S1 shielded below MA60
    assert w[1] == 0.0  # S2 skipped by max_per_category=1 (same 科技 as S1)
    assert w[2] > 0.4   # S3 picked
    assert w[4] > 0.4   # S1's slot redirected to cash

    # GPU batch scorer returns finite rewards
    sc_b = torch.tensor(sc, dtype=torch.float32).view(1, 5, 1).expand(2, 5, t_len).clone()
    res_gpu = batch_score_1b_tensor(sc_b, panel, 0, t_len - 1)
    assert res_gpu.shape == (2,) and torch.isfinite(res_gpu).all()

    # Causality check: mutate after bar 70 leaves simulation nav[:69] identical
    sc_mat = np.tile(sc[:, None], (1, t_len))
    n1 = simulate_sector_rotation(sc_mat, panel, 0, t_len - 1, top_k=2, buffer_rank=3)["nav"].values
    px_m = px.copy(); px_m[:, 71:] *= 3.0
    p_mut = {**panel, "hfq_open": pd.DataFrame(px_m.T, index=dates, columns=codes), "hfq_close": pd.DataFrame(px_m.T, index=dates, columns=codes), "raw_open": pd.DataFrame(px_m.T, index=dates, columns=codes)}
    p_mut.pop("_cached_sector", None)
    n2 = simulate_sector_rotation(sc_mat, p_mut, 0, t_len - 1, top_k=2, buffer_rank=3)["nav"].values
    assert np.allclose(n1[:69], n2[:69], atol=1e-12)


def test_5a_bond_rate_shield_blocks_tlt_ief_on_tnx_spike_and_stays_causal():
    codes = ["SPY", "TLT", "IEF", "SHY"]
    dates = pd.bdate_range("2024-01-02", periods=90).strftime("%Y-%m-%d").tolist()
    t_len = len(dates)
    px = np.tile(np.linspace(100.0, 120.0, t_len), (4, 1))  # all above MA60!
    tnx = np.full(t_len, 3.0)
    tnx[70:] = 4.2  # +120bps yield spike > +0.25bps above MA60
    panel = {
        "cfg": {
            "codes": codes, "risky_codes": ["SPY", "TLT", "IEF"], "harbor_cash_code": "SHY",
            "rules": {
                "vix_panic_threshold": 35.0, "bond_rate_shield": True, "bond_rate_spike_bps": 0.25,
                "buy_fee_rate": 0.0001, "slippage_rate": 0.0001, "initial_capital": 20000.0,
            },
        },
        "codes": codes, "names": {c: c for c in codes}, "dates": dates,
        "hfq_open": pd.DataFrame(px.T, index=dates, columns=codes),
        "hfq_close": pd.DataFrame(px.T, index=dates, columns=codes),
        "raw_open": pd.DataFrame(px.T, index=dates, columns=codes),
        "vix": np.full(t_len, 15.0),
        "tnx": tnx,
    }
    sc = np.array([1.0, 3.0, 2.0, 0.0])  # TLT & IEF top-2
    w_calm, _, _ = compute_target_weights_5a(sc, panel, 65, top_k=2, buffer_rank=3)
    assert w_calm[1] > 0.4 and w_calm[2] > 0.4 and w_calm[3] == 0.0

    w_spike, _, _ = compute_target_weights_5a(sc, panel, 75, top_k=2, buffer_rank=3)
    assert w_spike[1] == 0.0 and w_spike[2] == 0.0 and np.isclose(w_spike[3], 1.0)

    # GPU batch scorer runs cleanly & returns finite rewards
    sc_b = torch.tensor(sc, dtype=torch.float32).view(1, 4, 1).expand(2, 4, t_len).clone()
    out_g = batch_score_us_tensor(sc_b, panel, 0, t_len - 1)
    assert out_g.shape == (2,) and torch.isfinite(out_g).all()

    # Causality check: mutate tnx after bar 70 leaves nav[:71] identical
    sc_mat = np.tile(sc[:, None], (1, t_len))
    n1 = simulate_us_rotation(sc_mat, panel, 0, t_len - 1, rebalance_freq="daily")["nav"].values
    tnx_m = tnx.copy(); tnx_m[71:] = 8.0
    p_mut = {**panel, "tnx": tnx_m}
    p_mut.pop("_cache", None)
    n2 = simulate_us_rotation(sc_mat, p_mut, 0, t_len - 1, rebalance_freq="daily")["nav"].values
    assert np.allclose(n1[:71], n2[:71], atol=1e-12)
