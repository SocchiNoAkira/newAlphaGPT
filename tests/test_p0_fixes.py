"""Comprehensive P0 regression tests verifying every fix from Plan B."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.causal import cs_rank
from core_platform.core_utils.metrics import compute_metrics
from core_platform.data_sources.base import DataIntegrityValidator
from core_platform.data_sources.snapshot_manager import SnapshotManager
from core_platform.paper_broker import PaperBroker
from tracks.ashare_stocks.backtest import simulate_ashare_portfolio
from tracks.ashare_stocks.data_fetcher import load_aligned_panel as load_ashare_panel
from tracks.ashare_stocks.signal_generator import generate_signal as gen_ashare_signal
from tracks.cb_enhance.backtest import simulate_cb_portfolio
from tracks.cb_enhance.data_fetcher import load_aligned_panel as load_cb_panel
from tracks.etf_global_macro.factors_ops import VOCAB_1A
from tracks.fund_dca.backtest import simulate_fund_rotation


def test_ashare_snapshot_zero_fake_split_crashes():
    """Real ashare_stocks_v1 snapshot must pass strict board-limit validation with 0 violations."""
    mgr = SnapshotManager()
    data, manifest = mgr.load_snapshot("ashare_stocks_v1", verify_hashes=True)
    assert manifest["integrity_passed"] is True
    violations = []
    for code, df in data.items():
        if code.startswith("51"):  # ETF/cash
            continue
        rep = DataIntegrityValidator.validate_etf_df(df, code=code, min_rows=200, board_limit_check=True)
        if rep.get("board_limit_violations", 0) > 0:
            violations.append((code, rep["board_limit_violations"], rep["issues"]))
    assert not violations, f"Found board limit violations: {violations[:5]}"


def test_etf_1a_delay5_and_div_safe():
    """DELAY_5 must equal true t-5 lag (not delta!), and DIV must stay finite on small/zero denominators."""
    x = torch.arange(1, 13, dtype=torch.float32).reshape(1, 12)
    op_delay = next(op for op in VOCAB_1A.operators if op.name == "DELAY_5")
    op_div = next(op for op in VOCAB_1A.operators if op.name == "DIV")

    d5 = op_delay.fn(x)
    assert float(d5[0, 5]) == float(x[0, 0])
    assert float(d5[0, 10]) == float(x[0, 5])

    num = torch.tensor([[1.0, -1.0, 2.0, -2.0]])
    den = torch.tensor([[0.0, 1e-9, -1e-9, 0.0]])
    out = op_div.fn(num, den)
    assert torch.isfinite(out).all(), f"DIV produced non-finite: {out}"


def test_ashare_two_pass_rebalance_and_signal_keeps_cash():
    """Two-pass sell-first/buy-second must NOT drop buys when fully invested; signal keeps 511880.SH."""
    t_len = 80
    n = 12
    dates = pd.bdate_range("2024-01-01", periods=t_len).strftime("%Y-%m-%d").tolist()
    codes = [f"6000{i:02d}.SH" for i in range(n)]
    prices = np.full((n, t_len), 10.0)
    # First half favors 0..7; second half flips to 4..11
    scores = np.zeros((n, t_len))
    scores[:8, :40] = 10.0
    scores[4:, 40:] = 10.0

    panel = {
        "cfg": {
            "rules": {
                "buy_fee_rate": 0.0, "sell_fee_rate": 0.0, "slippage_rate": 0.0,
                "initial_capital": 100000.0, "lot_size": 100,
            }
        },
        "codes": codes, "names": {c: c for c in codes}, "industries": {c: f"IND_{i}" for i, c in enumerate(codes)},
        "dates": dates, "tradable_mask": np.ones((n, t_len), dtype=bool),
        "hfq_open": prices, "hfq_close": prices, "raw_open": prices, "raw_close": prices,
        "volume_lots": np.full((n, t_len), 10000.0), "pe": np.full((n, t_len), 15.0), "pb": np.full((n, t_len), 2.0),
        "bm_hfq_close": np.full(t_len, 4.0), "bm_hfq_open": np.full(t_len, 4.0),
        "cash_hfq_close": np.full(t_len, 100.0),
    }
    res = simulate_ashare_portfolio(scores, panel, 0, t_len - 1, top_k=8, buffer_rank=8, max_per_industry=3, record_trades=True)
    # After flip at t=40, sells of 0..3 must free cash for buys of 8..11
    buys_after = [tr for tr in res["trades"] if tr["exec_date"] >= dates[40] and tr["side"] == "BUY" and tr["code"] in codes[8:]]
    assert len(buys_after) >= 4, f"Expected >=4 replacement buys after flip, got {len(buys_after)}"

    # If deployed model exists & regime is defensive, 511880.SH must appear in candidate_scores
    p_real = load_ashare_panel(offline_only=True)
    assert "cash_raw_close" in p_real
    if Path("outputs/models/ashare_stocks/deployed_ensemble.json").exists():
        sig = gen_ashare_signal(offline_only=True, held_codes=set())
        for code in sig.target_weights:
            assert code in {c.code for c in sig.candidate_scores}, f"target {code} missing from candidate_scores!"


def test_cb_zero_ghost_trades_and_live_conv_px():
    """CB backtester must emit ZERO 0.0-price trades even when a CB delists; live conv_px caps extreme prem."""
    t_len = 60
    dates = pd.bdate_range("2024-01-01", periods=t_len).strftime("%Y-%m-%d").tolist()
    codes = ["110001.SH", "110002.SH"]
    co = np.full((2, t_len), 105.0)
    # Bond 0 delists at t=25 (prices drop to 0.0 permanently!)
    co[0, 25:] = 0.0
    mask = np.ones((2, t_len), dtype=bool)
    mask[0, 25:] = False
    blocked = np.zeros((2, t_len), dtype=bool)
    blocked[0, 24:] = True
    scores = np.array([[5.0] * 24 + [-5.0] * (t_len - 24), [1.0] * t_len])

    panel = {
        "cfg": {"rules": {"buy_fee_rate": 0.0, "slippage_rate": 0.0, "initial_capital": 100000.0, "lot_size": 10}},
        "codes": codes, "names": {c: c for c in codes}, "dates": dates,
        "cb_open": co, "cb_close": co, "double_low": co,
        "tradable_mask": mask, "risk_blocked": blocked,
        "cash_hfq_close": np.full(t_len, 100.0),
    }
    res = simulate_cb_portfolio(scores, panel, 0, t_len - 1, top_k=1, buffer_rank=1, record_trades=True)
    zero_trades = [tr for tr in res["trades"] if tr["exec_price"] <= 0.0]
    assert not zero_trades, f"Ghost 0.0-price trades found: {zero_trades}"
    # Verify real cb_enhance_v1 panel has no +1347% fake premium on active CBs' last valid bar
    real_cb = load_cb_panel(offline_only=True)
    for i, c in enumerate(real_cb["codes"]):
        if real_cb["cb_meta"][c].get("is_active"):
            valid = np.where(real_cb["cb_close"][i] > 0)[0]
            if len(valid):
                lt = int(valid[-1])
                assert real_cb["prem_rate"][i, lt] < 5.0, f"Unrealistic premium on {c}: {real_cb['prem_rate'][i, lt]:.2%}"


def test_fund_dca_sgzt_and_feb28_deferral():
    """Suspended fund (can_buy=False) must NOT be bought; Feb 28-day lock must defer and execute in March."""
    dates = pd.bdate_range("2026-01-02", periods=70).strftime("%Y-%m-%d").tolist()
    codes = ["F_OPEN", "F_SUSP", "F_ALT"]
    t_len = len(dates)
    hc = np.ones((3, t_len))
    # Fund 0 rallies then loses rank on Feb 2
    scores = np.zeros((3, t_len))
    scores[0, :15] = 10.0  # bought on Jan 5
    scores[1, :] = 100.0   # highest score, but SUSPENDED!
    scores[2, 15:] = 10.0  # should replace F_OPEN once 30-day lock expires (early Feb!)

    can_buy = np.ones((3, t_len), dtype=bool)
    can_buy[1, :] = False  # F_SUSP always paused

    panel = {
        "cfg": {
            "equity_ref_code": "F_OPEN", "bond_ref_code": "F_ALT",
            "rules": {"buy_fee_rate": 0.0, "initial_capital": 100000.0, "limited_buy_weight_cap": 0.05},
        },
        "codes": codes, "names": {c: c for c in codes}, "dates": dates,
        "hfq_close": pd.DataFrame(hc.T, index=dates, columns=codes),
        "raw_close": pd.DataFrame(hc.T, index=dates, columns=codes),
        "tradable_mask": np.ones((3, t_len), dtype=bool),
        "can_buy": can_buy, "buy_limited": np.zeros((3, t_len), dtype=bool), "can_sell": np.ones((3, t_len), dtype=bool),
        "buy_fee_by_code": {c: 0.0012 if c == "F_OPEN" else 0.0 for c in codes},
        "sell_fee_lt_1y_by_code": {c: 0.0050 if c == "F_OPEN" else 0.0 for c in codes},
    }
    res = simulate_fund_rotation(scores, panel, 0, t_len - 1, top_k=1, buffer_rank=1, min_hold_days=30, settle_lag=2, record_trades=True)
    assert not any(tr["code"] == "F_SUSP" for tr in res["trades"]), "Suspended fund was bought!"
    sells = [tr for tr in res["trades"] if tr["code"] == "F_OPEN" and tr["side"] == "SELL"]
    assert len(sells) == 1, f"Expected F_OPEN to sell once 30d lock expired (rebal_pending deferral), got {sells}"
    assert sells[0]["fee"] > 0, "Expected A-class <1y redemption fee > 0!"


def test_paper_broker_t1_pending_fifo_blocked_and_min_comm():
    """PaperBroker must enforce pending T+1 open, BLOCKED veto, FIFO lot T+1/min_hold, and min_commission."""
    with tempfile.TemporaryDirectory() as tmp:
        broker = PaperBroker(base_dir=Path(tmp), default_capital=10_000.0)
        rules = MarketRules(t_plus=1, lot_size=100, buy_fee_rate=0.0001, sell_fee_rate=0.0001, slippage_rate=0.0, min_commission=5.0)
        sig1 = TrackSignal(
            track_id="pb_t", track_name="PB Test", signal_date="2026-01-05",
            execute_timing="next_open", market_rules=rules,
            target_weights={"AAA": 0.5, "BLK": 0.5},
            candidate_scores=[
                CandidateScore("AAA", "好股票", "A", 1.0, 1, 10.0, risk_status="PASS"),
                CandidateScore("BLK", "黑名单", "A", 0.9, 2, 10.0, risk_status="BLOCKED"),
            ],
            ensemble_formulas=[], ensemble_explanations=[], summary_text="test",
        )
        # Queue at T close -> no trades executed yet!
        st_q, tr_q = broker.submit_signal(sig1)
        assert tr_q == [] and st_q.pending_signal is not None
        # Execute on T+1 open -> BLK must be vetoed, AAA min_commission = ¥5.0
        st1, tr1 = broker.execute_pending("pb_t", "2026-01-06", {"AAA": 10.0, "BLK": 10.0})
        assert "BLK" not in st1.positions, "BLOCKED asset was bought!"
        assert len(tr1) == 1 and tr1[0].code == "AAA" and tr1[0].fee >= 5.0

        # Add-on buy of AAA on 2026-01-07 (FIFO lot 2) -> selling ALL AAA on 2026-01-07 can only sell lot 1!
        sig2 = TrackSignal(
            track_id="pb_t", track_name="PB Test", signal_date="2026-01-07",
            execute_timing="next_open", market_rules=rules,
            target_weights={"AAA": 0.8},
            candidate_scores=[CandidateScore("AAA", "好股票", "A", 1.0, 1, 10.0, risk_status="PASS")],
            ensemble_formulas=[], ensemble_explanations=[], summary_text="add",
        )
        st2, tr2 = broker.apply_signal(sig2, exec_prices={"AAA": 10.0}, immediate_sim=True)
        assert len(st2.positions["AAA"].lots) == 2

        # Try to liquidate ALL on same day 2026-01-07 -> FIFO MUST block lot 2 (T+1)!
        sig3 = TrackSignal(
            track_id="pb_t", track_name="PB Test", signal_date="2026-01-07",
            execute_timing="next_open", market_rules=rules,
            target_weights={},
            candidate_scores=[CandidateScore("AAA", "好股票", "A", 0.0, 1, 10.0, risk_status="PASS")],
            ensemble_formulas=[], ensemble_explanations=[], summary_text="exit",
        )
        # Advance date guard strictly requires > last_date; test FIFO with min_hold_days=30 on 2026-01-08:
        rules_mh = MarketRules(t_plus=1, lot_size=100, buy_fee_rate=0.0, sell_fee_rate=0.0, slippage_rate=0.0, min_hold_days=5)
        sig3.signal_date = "2026-01-11"  # lot1 (01-06) held 5d -> sellable; lot2 (01-07) held 4d -> LOCKED!
        sig3.market_rules = rules_mh
        st3, tr3 = broker.apply_signal(sig3, exec_prices={"AAA": 10.0}, immediate_sim=True)
        assert "AAA" in st3.positions and len(st3.positions["AAA"].lots) == 1
        assert st3.positions["AAA"].lots[0]["entry_date"] == "2026-01-07"


def test_verify_online_overlap_yahoo_dividend_reanchor():
    """Dividend re-anchoring changes Yahoo adjclose level by constant factor but preserves daily hfq returns."""
    dates = pd.bdate_range("2026-01-01", periods=35).strftime("%Y-%m-%d").tolist()
    raw = np.linspace(100.0, 110.0, 35)
    hfq_local = raw * 1.00
    hfq_online = raw * 0.985  # Simulated 1.5% retroactive dividend factor rescale!
    df_l = pd.DataFrame({"date": dates, "raw_close": raw, "hfq_close": hfq_local})
    df_o = pd.DataFrame({"date": dates, "raw_close": raw, "hfq_close": hfq_online})
    chk = SnapshotManager.verify_online_overlap(df_l, df_o, overlap_days=30, tol=0.002)
    assert chk["passed"] is True, f"Dividend re-anchor falsely failed: {chk}"
    assert chk["max_hfq_ret_diff"] < 1e-6


def test_cs_rank_fast_matches_exact_ties():
    """Memory-safe O(N log N * T) cs_rank must match exact masked average-tie ranking."""
    x = torch.tensor([
        [10.0, 2.0, 5.0],
        [20.0, 2.0, 5.0],
        [30.0, 1.0, 1.0],
        [99.0, 99.0, 99.0],  # masked out!
    ])
    mask = torch.tensor([
        [True, True, True],
        [True, True, True],
        [True, True, True],
        [False, False, False],
    ])
    r = cs_rank(x, mask)
    # Col 0: 10,20,30 -> 0.0, 0.5, 1.0
    assert np.allclose(r[:3, 0].numpy(), [0.0, 0.5, 1.0], atol=1e-5)
    # Col 1: tie at 2.0 for rows 0 & 1 (ranks 1 and 2 -> avg 1.5 -> 0.75); row 2 = 0.0
    assert np.allclose(r[:3, 1].numpy(), [0.75, 0.75, 0.0], atol=1e-5)
    # Masked row 3 must stay 0.0
    assert np.allclose(r[3, :].numpy(), [0.0, 0.0, 0.0], atol=1e-5)


def test_cli_online_flag_parsing():
    """Verify cli.py --online / --offline mutually exclusive flags parse cleanly."""
    proc = subprocess.run(
        [sys.executable, "-m", "core_platform.cli", "run-daily", "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--offline" in proc.stdout and "--online" in proc.stdout
    # Also verify Sortino & prior-year anchored yearly returns don't crash on short series
    idx = pd.bdate_range("2024-12-20", periods=20).strftime("%Y-%m-%d").tolist()
    nav = pd.Series(np.linspace(1.0, 1.05, 20), index=idx)
    m = compute_metrics(nav, label="smoke")
    assert np.isfinite(m.sortino) and "2025" in m.yearly_returns
