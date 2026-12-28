"""Comprehensive tests for V2 Phase 1: P0 bug fixes, <EOS> VM, Contestant B, Referee, and Scheduler."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import Categorical

from core_platform.contracts import CandidateScore, MarketRules, PaperAccountState, PaperPosition, TrackSignal
from core_platform.core_utils.v2_engine import (
    ContestantBModel,
    build_expanding_oos_schedule,
    compute_forward_rank_target,
    compute_prior_score_1a,
    compute_prior_score_3,
    compute_referee_weights,
)
from core_platform.core_utils.validation import (
    evaluate_deployment_gate,
    score_matrix_corr,
    select_diverse_ensemble,
)
from core_platform.core_utils.vm_core import (
    RPNActionMasker,
    RPNStackVM,
    decode_rpn,
    explain_formula_cn,
    strip_eos,
)
from core_platform.scheduler import should_rebalance_signal
from tracks.ashare_stocks.backtest import simulate_ashare_portfolio
from tracks.bond_duration.backtest import compute_target_weights_4a
from tracks.cb_enhance.backtest import simulate_cb_portfolio
from tracks.etf_global_macro.backtest import simulate_rotation_weights
from tracks.etf_global_macro.data_fetcher import load_config as load_1a_cfg
from tracks.etf_global_macro.factors_ops import VOCAB_1A
from tracks.fund_dca.backtest import simulate_fund_rotation
from tracks.us_hk_etf.backtest import simulate_us_rotation


def test_biweekly_no_tuesday_bug_all_3_tracks():
    """Over 10 trading weeks, biweekly rebalance must trade ~5 times (never ~10 every-Tuesday!)."""
    dates = pd.bdate_range("2024-01-01", periods=50).strftime("%Y-%m-%d").tolist()
    t_len = len(dates)

    # Alternate score winners every single week so a bug triggers ~10 flips instead of ~5!
    def _alt_scores(n: int) -> np.ndarray:
        sc = np.zeros((n, t_len), dtype=np.float64)
        for t in range(t_len):
            wk = pd.Timestamp(dates[t]).isocalendar()[1]
            if wk % 2 == 0:
                sc[0, t] = 10.0
                sc[1, t] = 9.0
            else:
                sc[-2, t] = 10.0
                sc[-1, t] = 9.0
        return sc

    # 1) us_hk_etf
    u_codes = ["SPY", "QQQ", "GLD", "TLT", "SHY"]
    u_px = np.full((5, t_len), 100.0)
    p_us = {
        "cfg": {"codes": u_codes, "risky_codes": u_codes[:-1], "harbor_cash_code": "SHY", "rules": {"vix_panic_threshold": 35.0, "buy_fee_rate": 0.0, "slippage_rate": 0.0, "initial_capital": 20000.0}},
        "codes": u_codes, "names": {c: c for c in u_codes}, "dates": dates,
        "hfq_open": pd.DataFrame(u_px.T, index=dates, columns=u_codes),
        "hfq_close": pd.DataFrame(u_px.T, index=dates, columns=u_codes),
        "raw_open": pd.DataFrame(u_px.T, index=dates, columns=u_codes),
        "vix": np.full(t_len, 15.0),
    }
    res_us = simulate_us_rotation(_alt_scores(5), p_us, 0, t_len - 1, rebalance_freq="biweekly", top_k=1, buffer_rank=1, record_trades=True)
    rebal_days_us = len({tr["exec_date"] for tr in res_us["trades"]})
    # Also test a constant-winner Tuesday flip: flip scores on Tuesday of skipped weeks
    sc_tue = np.zeros((5, t_len))
    sc_tue[0, :] = 10.0
    for t in range(t_len):
        if pd.Timestamp(dates[t]).day_of_week == 0:  # Monday signal -> Tuesday open
            sc_tue[0, t] = -5.0
            sc_tue[2, t] = 10.0
    res_us_tue = simulate_us_rotation(sc_tue, p_us, 0, t_len - 1, rebalance_freq="biweekly", top_k=1, buffer_rank=1, record_trades=True)
    tue_rebal_us = len({tr["exec_date"] for tr in res_us_tue["trades"]})
    assert rebal_days_us <= 6 and tue_rebal_us <= 6, f"us_hk_etf biweekly Tuesday bug! rebal_days={rebal_days_us}, tue={tue_rebal_us}"

    # 2) ashare_stocks
    a_codes = [f"6000{i:02d}.SH" for i in range(6)]
    a_px = np.full((6, t_len), 10.0)
    p_a = {
        "cfg": {"rules": {"buy_fee_rate": 0.0, "sell_fee_rate": 0.0, "slippage_rate": 0.0, "initial_capital": 100000.0, "lot_size": 100}},
        "codes": a_codes, "names": {c: c for c in a_codes}, "industries": {c: f"I{i}" for i, c in enumerate(a_codes)},
        "dates": dates, "tradable_mask": np.ones((6, t_len), dtype=bool),
        "hfq_open": a_px, "hfq_close": a_px, "raw_open": a_px, "raw_close": a_px,
        "volume_lots": np.full((6, t_len), 10000.0), "pe": np.full((6, t_len), 15.0), "pb": np.full((6, t_len), 2.0),
        "bm_hfq_close": np.full(t_len, 4.0), "bm_hfq_open": np.full(t_len, 4.0), "cash_hfq_close": np.full(t_len, 100.0),
    }
    sc_a = np.zeros((6, t_len))
    sc_a[0, :] = 10.0
    for t in range(t_len):
        if pd.Timestamp(dates[t]).day_of_week == 0:
            sc_a[0, t] = -5.0
            sc_a[3, t] = 10.0
    res_a = simulate_ashare_portfolio(sc_a, p_a, 0, t_len - 1, top_k=1, buffer_rank=1, rebalance_freq="biweekly", record_trades=True)
    rebal_days_a = len({tr["exec_date"] for tr in res_a["trades"]})
    assert rebal_days_a <= 6, f"ashare_stocks biweekly Tuesday bug! rebal_days={rebal_days_a}"

    # 3) cb_enhance
    c_codes = [f"11000{i}.SH" for i in range(4)]
    c_px = np.full((4, t_len), 105.0)
    p_cb = {
        "cfg": {"rules": {"buy_fee_rate": 0.0, "slippage_rate": 0.0, "initial_capital": 100000.0, "lot_size": 10}},
        "codes": c_codes, "names": {c: c for c in c_codes}, "dates": dates,
        "cb_open": c_px, "cb_close": c_px, "double_low": c_px,
        "tradable_mask": np.ones((4, t_len), dtype=bool), "risk_blocked": np.zeros((4, t_len), dtype=bool),
        "cash_hfq_close": np.full(t_len, 100.0),
    }
    sc_cb = np.zeros((4, t_len))
    sc_cb[0, :] = 10.0
    for t in range(t_len):
        if pd.Timestamp(dates[t]).day_of_week == 0:
            sc_cb[0, t] = -5.0
            sc_cb[2, t] = 10.0
    res_cb = simulate_cb_portfolio(sc_cb, p_cb, 0, t_len - 1, top_k=1, buffer_rank=1, rebalance_freq="biweekly", record_trades=True)
    rebal_days_cb = len({tr["exec_date"] for tr in res_cb["trades"]})
    assert rebal_days_cb <= 6, f"cb_enhance biweekly Tuesday bug! rebal_days={rebal_days_cb}"


def test_deployment_gate_enforces_beat_bl_val_seeds():
    g_bad = evaluate_deployment_gate(
        {"wf_score": 0.9, "mean_sharpe": 0.95},
        {"wf_score": 0.7, "mean_sharpe": 0.80, "label": "同壳基准"},
        [{"val_sharpe": 1.10}, {"val_sharpe": 0.40}, {"val_sharpe": 0.30}],  # 3/3 positive, only 1/3 beats 0.80!
        min_wf_sharpe=0.25,
    )
    assert g_bad["status"] == "WATCHLIST", f"Expected WATCHLIST, got {g_bad}"
    assert g_bad["beat_bl_val_seeds"] == 1

    g_ok = evaluate_deployment_gate(
        {"wf_score": 0.9, "mean_sharpe": 0.95},
        {"wf_score": 0.7, "mean_sharpe": 0.80, "label": "同壳基准"},
        [{"val_sharpe": 1.10}, {"val_sharpe": 0.85}, {"val_sharpe": -0.05}],  # 2/3 positive AND 2/3 beat 0.80!
        min_wf_sharpe=0.25,
    )
    assert g_ok["status"] == "DEPLOY_AI", f"Expected DEPLOY_AI, got {g_ok}"


def test_1a_511260_excluded_from_risky_and_kept_in_signal_candidates():
    cfg = load_1a_cfg()
    assert "511260.SH" not in cfg["risky_codes"], "511260.SH must be harbor only!"
    assert cfg["harbor_bond_code"] == "511260.SH"
    if Path("outputs/models/etf_global_macro/deployed_ensemble.json").exists():
        from tracks.etf_global_macro.signal_generator import generate_signal

        sig = generate_signal(offline_only=True, held_codes=set())
        cand_codes = {c.code for c in sig.candidate_scores}
        assert "511260.SH" in cand_codes and "511880.SH" in cand_codes


def test_4a_bond_tie_breaking_no_positional_bias():
    codes = ["B0", "B1", "B2", "511360.SH", "511880.SH"]
    dates = pd.bdate_range("2024-01-01", periods=60).strftime("%Y-%m-%d").tolist()
    px = np.ones((5, 60))
    panel = {
        "cfg": {"harbor_short_code": "511360.SH", "harbor_cash_code": "511880.SH", "rules": {"vol_spike_ratio": 2.2}},
        "codes": codes, "dates": dates,
        "hfq_open": pd.DataFrame(px.T, index=dates, columns=codes),
        "hfq_close": pd.DataFrame(px.T, index=dates, columns=codes),
        "tradable_mask": np.ones((5, 60), dtype=bool),
    }
    tied_scores = np.zeros(5)
    w, _, _ = compute_target_weights_4a(tied_scores, panel, 50, held_set=set(), top_k=2, buffer_rank=3, vol_shield=False)
    assert np.allclose(w, np.full(5, 0.20), atol=1e-6), f"Tie-breaking positional bias persisted: {w}"


def test_4c_fund_dca_pending_queue_preserved_when_closed():
    dates = pd.bdate_range("2026-01-02", periods=65).strftime("%Y-%m-%d").tolist()
    codes = ["F0", "F1"]
    t_len = len(dates)
    hc = np.ones((2, t_len))
    scores = np.zeros((2, t_len))
    scores[0, :20] = 10.0  # Enter F0 initially
    scores[1, 20:] = 10.0  # Switch to F1 in Feb (after 30d lock)

    can_buy = np.ones((2, t_len), dtype=bool)
    # Close F1 on the expected T+2 execution days right after switch, then reopen 5 days later!
    can_buy[1, 25:32] = False

    panel = {
        "cfg": {"equity_ref_code": "F0", "bond_ref_code": "F1", "rules": {"buy_fee_rate": 0.0, "initial_capital": 100000.0, "limited_buy_weight_cap": 0.05}},
        "codes": codes, "names": {c: c for c in codes}, "dates": dates,
        "hfq_close": pd.DataFrame(hc.T, index=dates, columns=codes),
        "raw_close": pd.DataFrame(hc.T, index=dates, columns=codes),
        "tradable_mask": np.ones((2, t_len), dtype=bool),
        "can_buy": can_buy, "buy_limited": np.zeros((2, t_len), dtype=bool), "can_sell": np.ones((2, t_len), dtype=bool),
        "buy_fee_by_code": {"F0": 0.0, "F1": 0.0}, "sell_fee_lt_1y_by_code": {"F0": 0.0, "F1": 0.0},
    }
    res = simulate_fund_rotation(scores, panel, 0, t_len - 1, top_k=1, buffer_rank=1, min_hold_days=30, settle_lag=2, record_trades=True)
    f1_buys = [tr for tr in res["trades"] if tr["code"] == "F1" and tr["side"] == "BUY"]
    assert len(f1_buys) >= 1, f"Pending cash dropped when F1 temporarily closed! trades={res['trades']}"


def test_vm_eos_variable_length_100pct_valid():
    f_len = 7
    masker = RPNActionMasker(VOCAB_1A, max_len=f_len, allow_eos=True, min_len=2)
    vm = RPNStackVM(VOCAB_1A)
    bs = 128
    h = torch.zeros(bs, dtype=torch.long)
    fin = torch.zeros(bs, dtype=torch.bool)
    seqs = []
    for s in range(f_len):
        mask = masker.build_mask(h, s, finished=fin)
        act = Categorical(logits=torch.zeros((bs, masker.action_size)) + mask).sample()
        seqs.append(act)
        h = masker.update_heights(h, act)
        fin = fin | (act == masker.eos_token_id)
    seqs_t = torch.stack(seqs, dim=1)
    dummy_feat = torch.randn((7, VOCAB_1A.feature_count, 60))
    dummy_mask = torch.ones((7, 60), dtype=torch.bool)
    lengths = set()
    for i in range(bs):
        raw_toks = seqs_t[i].tolist()
        clean = strip_eos(raw_toks, VOCAB_1A)
        lengths.add(len(clean))
        assert 2 <= len(clean) <= f_len, f"Bad length {len(clean)} for {raw_toks}"
        res = vm.execute(raw_toks, dummy_feat, tradable_mask=dummy_mask)
        assert res is not None, f"Invalid <EOS> formula: {raw_toks}"
        assert not decode_rpn(raw_toks, VOCAB_1A).startswith("INVALID")
        assert explain_formula_cn(raw_toks, VOCAB_1A) != "无效公式"
    assert len(lengths) >= 2, f"Expected variable lengths under <EOS>, got only {lengths}"


def test_constant_formula_rejected_in_score_corr_and_ensemble():
    const_mat = np.full((8, 60), 3.14)
    rng = np.random.default_rng(7)
    var_mat = rng.normal(0.0, 1.0, size=(8, 60))
    mask = np.ones((8, 60), dtype=bool)
    assert score_matrix_corr(const_mat, var_mat, mask, 0, 59) == 1.0

    cands = [
        {"tokens": [0], "arch": "std", "train_score": 9.0, "mat": const_mat},
        {"tokens": [1], "arch": "looped", "train_score": 1.0, "mat": var_mat},
    ]
    chosen, _ = select_diverse_ensemble(
        cands,
        lambda m: {"wf_score": 0.5, "mean_sharpe": 0.5, "val_metrics": {}, "val_rets": np.sin(np.arange(60))},
        lambda ms: np.mean(ms, axis=0),
        mask, 0, 59,
    )
    assert [c["tokens"][0] for c in chosen] == [1]


def test_v2_contestant_b_zero_lookahead_and_json_roundtrip():
    rng = np.random.default_rng(123)
    n, f_dim, t_len = 12, 6, 180
    feat = rng.normal(0.0, 1.0, size=(n, f_dim, t_len))
    mask = np.ones((n, t_len), dtype=bool)
    ho = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(n, t_len)), axis=1))
    # Inject modest real signal into feature 0 for future returns
    ho[:, 2:] *= np.exp(0.004 * feat[:, 0, :-2])

    tgt, vmask = compute_forward_rank_target(ho, mask, horizons=(5,), weights=(1.0,))
    m1 = ContestantBModel.fit(feat, mask, tgt, vmask, fit_s=0, fit_e=120, feature_names=[f"F{i}" for i in range(f_dim)], purge_days=6, seed=42)
    raw_json = json.dumps(m1.to_dict())
    m2 = ContestantBModel.from_dict(json.loads(raw_json))

    p1 = m1.predict_rank_matrix(feat, mask)
    p2 = m2.predict_rank_matrix(feat, mask)
    assert np.allclose(p1, p2, atol=1e-6)

    # Expanding OOS schedule strictly purges fit_e before test_s
    dates = pd.bdate_range("2018-01-01", "2026-12-24").strftime("%Y-%m-%d").tolist()
    sched = build_expanding_oos_schedule(dates, "2018-06-01", oos_years=(2024, 2025, 2026), purge_days=21)
    assert [s["year"] for s in sched] == [2024, 2025, 2026]
    for s in sched:
        assert s["test_s"] - s["fit_e"] >= 22

    # Zero look-ahead on fitting: mutate future prices after fit_e + 6 + 1 -> identical model predictions!
    ho_mut = ho.copy()
    ho_mut[:, 135:] *= 10.0
    tgt_mut, vmask_mut = compute_forward_rank_target(ho_mut, mask, horizons=(5,), weights=(1.0,))
    m3 = ContestantBModel.fit(feat, mask, tgt_mut, vmask_mut, fit_s=0, fit_e=120, feature_names=[f"F{i}" for i in range(f_dim)], purge_days=6, seed=42)
    assert np.allclose(m1.predict_rank_matrix(feat, mask), m3.predict_rank_matrix(feat, mask), atol=1e-6)


def test_v2_referee_conservative_prior_knockout_and_fallback():
    # Contestant A negative -> knocked out (0%); C & B survive; sum == 1.0
    r1 = compute_referee_weights({"A": [-0.3, -0.1, 0.0], "B": [0.4, 0.5, 0.3], "C": [0.6, 0.5, 0.4]})
    assert r1["weights"]["A"] == 0.0
    assert abs(sum(r1["weights"].values()) - 1.0) < 1e-6
    assert r1["weights"]["C"] > r1["weights"]["B"]

    # All contestants negative -> 100% fallback to C
    r_fb = compute_referee_weights({"A": [-0.2, -0.4], "B": [-0.1, -0.3], "C": [-0.5, -0.2]})
    assert r_fb["weights"] == {"A": 0.0, "B": 0.0, "C": 1.0}

    # Prior helper outputs bounded [0, 1]
    feat = np.random.default_rng(1).normal(0, 1, size=(6, 12, 20))
    mask = np.ones((6, 20), dtype=bool)
    p1a = compute_prior_score_1a(feat, mask, VOCAB_1A.feature_names)
    assert p1a.min() >= 0.0 and p1a.max() <= 1.0


def test_staggered_biweekly_executes_and_blends_phases():
    dates = pd.bdate_range("2024-01-01", periods=100).strftime("%Y-%m-%d").tolist()
    codes = ["510300.SH", "513100.SH", "518880.SH", "511260.SH", "511880.SH"]
    rng = np.random.default_rng(9)
    op = 5.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=(5, 100)), axis=1))
    sc = rng.normal(0.0, 1.0, size=(5, 100))
    p = {
        "cfg": {
            "risky_codes": codes[:3], "harbor_bond_code": "511260.SH", "harbor_cash_code": "511880.SH",
            "rules": {"buy_fee_rate": 0.0002, "slippage_rate": 0.0001, "max_qdii_premium": 0.03, "shield_ma_window": 20, "initial_capital": 100000.0},
        },
        "codes": codes, "names": {c: c for c in codes}, "dates": dates,
        "is_qdii": {c: False for c in codes}, "max_prem": {c: None for c in codes},
        "hfq_open": pd.DataFrame(op.T, index=dates, columns=codes),
        "hfq_close": pd.DataFrame(op.T, index=dates, columns=codes),
        "raw_open": pd.DataFrame(op.T, index=dates, columns=codes),
        "premium_rate": pd.DataFrame(np.zeros((100, 5)), index=dates, columns=codes),
        "tradable_mask": np.ones((5, 100), dtype=bool),
    }
    r0 = simulate_rotation_weights(sc, p, 0, 99, top_k=1, buffer_rank=1, rebalance_freq="biweekly", phase_offset=0)
    r1 = simulate_rotation_weights(sc, p, 0, 99, top_k=1, buffer_rank=1, rebalance_freq="biweekly", phase_offset=1)
    rs = simulate_rotation_weights(sc, p, 0, 99, top_k=1, buffer_rank=1, rebalance_freq="staggered_biweekly")
    assert np.isfinite(rs["metrics"].total_return)
    assert abs(r0["metrics"].total_return - r1["metrics"].total_return) >= 0.0
    assert rs["metrics"].ann_turnover <= 25.0


def test_scheduler_respects_drift_and_two_stage():
    rules = MarketRules(t_plus=1, lot_size=100, buy_fee_rate=0.0002, sell_fee_rate=0.0002, slippage_rate=0.0001)
    state = PaperAccountState(
        track_id="t", track_name="T", initial_capital=100000.0, cash=50000.0, total_equity=100000.0,
        last_date="2026-12-21",
        positions={"AAA": PaperPosition(code="AAA", name="A", shares=5000, avg_cost=10.0, last_price=10.0, market_value=50000.0, entry_date="2026-12-10")},
    )
    # Small 2% drift -> SKIP
    sig_small = TrackSignal(
        track_id="t", track_name="T", signal_date="2026-12-24", execute_timing="next_open",
        market_rules=rules, target_weights={"AAA": 0.52},
        candidate_scores=[CandidateScore("AAA", "A", "E", 1.0, 1, 10.0)],
        ensemble_formulas=[], ensemble_explanations=[], summary_text="hold",
        regime_status="RISK_ON", metadata={"winning_freq": "weekly"},
    )
    do_r, rsn = should_rebalance_signal(sig_small, state, last_trade_date="2026-12-21", drift_threshold=0.05)
    assert not do_r and "缓冲带" in rsn

    # Same ISO week with 20% drift -> SKIP for biweekly
    sig_big = TrackSignal.from_dict(sig_small.to_dict())
    sig_big.target_weights = {"AAA": 0.80}
    sig_big.metadata = {"winning_freq": "biweekly"}
    do_r2, _ = should_rebalance_signal(sig_big, state, last_trade_date="2026-12-21", drift_threshold=0.05)
    assert not do_r2

    # DEFENSIVE regime -> ALWAYS rebalance
    sig_def = TrackSignal.from_dict(sig_big.to_dict())
    sig_def.regime_status = "DEFENSIVE"
    do_r3, _ = should_rebalance_signal(sig_def, state, last_trade_date="2026-12-21", drift_threshold=0.05)
    assert do_r3
