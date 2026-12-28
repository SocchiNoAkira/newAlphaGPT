"""Comprehensive P1 validation, multi-seed gating, fee-per-code, gold sizing & MCP tests."""
from __future__ import annotations

import json
import shlex
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.core_utils.validation import (
    build_walk_forward_folds,
    compute_wf_objective,
    evaluate_deployment_gate,
    rank_average_scores,
    select_diverse_ensemble,
)
from core_platform.data_sources.mcp_source import MCPFinanceDataSource
from core_platform.paper_broker import PaperBroker
from tracks.bond_duration.backtest import compute_target_weights_4a
from tracks.gold_macro.backtest import score_to_target_weights


def test_rank_average_scores_zero_tie_bias():
    """Exact ties must produce symmetric 0.50 average rank (zero positional bias!)."""
    mat = np.array([
        [1.0, 5.0],
        [1.0, 5.0],
        [1.0, 2.0],
        [1.0, 8.0],
    ])
    mask = np.ones((4, 2), dtype=bool)
    rk = rank_average_scores([mat], mask)
    assert np.allclose(rk[:, 0], [0.5, 0.5, 0.5, 0.5], atol=1e-8)
    # Col 1: 2.0->0.0, tied 5.0->0.5, 8.0->1.0
    assert np.allclose(rk[:, 1], [0.5, 0.5, 0.0, 1.0], atol=1e-8)


def test_walk_forward_folds_purged_and_zero_blind_test_overlap():
    dates = pd.bdate_range("2016-06-01", "2026-12-24").strftime("%Y-%m-%d").tolist()
    folds = build_walk_forward_folds(dates, "2016-06-01", "2023-12-31", embargo_days=5)
    assert len(folds) == 3
    for fd in folds:
        assert fd["val_end_date"] <= "2023-12-31", f"Blind test overlap: {fd}"
        assert fd["val_s"] - fd["train_e"] >= 6, f"Embargo violated: {fd}"

    # Short span (cb_enhance) yields 3 sequential 6-month folds strictly <= 2023-12-31
    short_dates = pd.bdate_range("2020-06-01", "2026-12-24").strftime("%Y-%m-%d").tolist()
    sf = build_walk_forward_folds(short_dates, "2020-06-01", "2023-12-31", embargo_days=5)
    assert len(sf) == 3
    for fd in sf:
        assert fd["val_end_date"] <= "2023-12-31"
        assert fd["val_s"] - fd["train_e"] >= 6


def test_select_diverse_ensemble_blocks_clones_and_never_degrades():
    rng = np.random.default_rng(1)
    m_best = rng.normal(0.0, 1.0, size=(6, 60))
    m_clone = -m_best.copy()  # negated algebraic clone!
    m_bad = rng.normal(0.0, 1.0, size=(6, 60))
    m_good = rng.normal(0.0, 1.0, size=(6, 60))

    cands = [
        {"tokens": [1], "arch": "looped", "train_score": 2.0, "mat": m_best},
        {"tokens": [2], "arch": "std", "train_score": 1.9, "mat": m_clone},
        {"tokens": [3], "arch": "std", "train_score": 1.8, "mat": m_bad},
        {"tokens": [4], "arch": "looped", "train_score": 1.7, "mat": m_good},
    ]

    def _eval(mat: np.ndarray):
        # Identify which matrices are combined
        if np.allclose(mat, m_best):
            return {"wf_score": 1.0, "mean_sharpe": 1.0, "val_metrics": {"sharpe": 1.0}, "val_rets": np.sin(np.arange(60))}
        if np.allclose(mat, m_clone):
            return {"wf_score": 0.99, "mean_sharpe": 0.99, "val_metrics": {"sharpe": 0.99}, "val_rets": np.cos(np.arange(60))}
        if np.allclose(mat, m_bad):
            return {"wf_score": 0.6, "mean_sharpe": 0.6, "val_metrics": {"sharpe": 0.6}, "val_rets": np.cos(np.arange(60) * 1.7)}
        if np.allclose(mat, m_good):
            return {"wf_score": 0.5, "mean_sharpe": 0.5, "val_metrics": {"sharpe": 0.5}, "val_rets": np.sin(np.arange(60) * 2.3)}
        # Combined check: adding m_bad crashes score to -0.5; adding m_good improves score to 1.25!
        c_bad = abs(float(np.corrcoef(mat.ravel(), ((m_best + m_bad) / 2.0).ravel())[0, 1]))
        if c_bad > 0.98:
            return {"wf_score": -0.5, "mean_sharpe": -0.5, "val_metrics": {}, "val_rets": np.zeros(60)}
        return {"wf_score": 1.25, "mean_sharpe": 1.25, "val_metrics": {}, "val_rets": np.zeros(60)}

    chosen, final_ev = select_diverse_ensemble(
        cands, _eval, lambda ms: np.mean(ms, axis=0), None, 0, 59,
        max_size=4, max_ret_corr=0.65, max_score_corr=0.80, min_val_sharpe=0.20,
    )
    toks = [c["tokens"][0] for c in chosen]
    assert 2 not in toks, f"Negated clone was NOT rejected! toks={toks}"
    assert 3 not in toks, f"Degrading formula was NOT rejected! toks={toks}"
    assert toks == [1, 4] and final_ev["wf_score"] == 1.25

    gate_pass = evaluate_deployment_gate(
        {"wf_score": 0.8, "mean_sharpe": 0.9},
        {"wf_score": 0.6, "mean_sharpe": 0.7, "label": "基准"},
        [{"val_sharpe": 0.9}, {"val_sharpe": 0.72}, {"val_sharpe": -0.1}],
        min_wf_sharpe=0.30,
    )
    assert gate_pass["status"] == "DEPLOY_AI"

    # Single-seed fluke (only 1/3 seeds beat baseline 0.70) MUST be downgraded to WATCHLIST!
    gate_fluke = evaluate_deployment_gate(
        {"wf_score": 0.8, "mean_sharpe": 0.9},
        {"wf_score": 0.6, "mean_sharpe": 0.7, "label": "基准"},
        [{"val_sharpe": 0.9}, {"val_sharpe": 0.5}, {"val_sharpe": -0.1}],
        min_wf_sharpe=0.30,
    )
    assert gate_fluke["status"] == "WATCHLIST"


def test_paper_broker_per_code_fees_c_class_zero():
    """C-class mutual fund (0.0000) must pay ¥0.00 fee while A-class (0.0012) pays exact 0.12%."""
    with tempfile.TemporaryDirectory() as tmp:
        broker = PaperBroker(base_dir=Path(tmp), default_capital=100_000.0)
        rules = MarketRules(
            t_plus=2, lot_size=1, buy_fee_rate=0.0005, sell_fee_rate=0.0, slippage_rate=0.0,
            buy_fee_by_code={"FUND_C": 0.0, "FUND_A": 0.0012},
            sell_fee_by_code={"FUND_C": 0.0, "FUND_A": 0.0050},
        )
        sig = TrackSignal(
            track_id="fee_test", track_name="Fee Test", signal_date="2026-01-05",
            execute_timing="same_day_close", market_rules=rules,
            target_weights={"FUND_C": 0.5, "FUND_A": 0.5},
            candidate_scores=[
                CandidateScore("FUND_C", "C类债基", "固收", 1.0, 1, 1.0),
                CandidateScore("FUND_A", "A类黄金", "黄金", 0.9, 2, 1.0),
            ],
            ensemble_formulas=[], ensemble_explanations=[], summary_text="buy",
        )
        _, trades = broker.apply_signal(sig)
        t_map = {t.code: t for t in trades}
        assert t_map["FUND_C"].fee == 0.0, f"C-class fund charged fee: {t_map['FUND_C'].fee}"
        assert t_map["FUND_A"].fee > 50.0, f"A-class fund fee too small: {t_map['FUND_A'].fee}"


def test_gold_trend_anchored_bull_and_bear_sizing():
    t_len = 300
    vol = np.full(t_len, 0.18)
    us_ret = np.zeros(t_len)
    score = np.zeros(t_len)
    # Bull regime: gc > ma60 -> average weight must stay high (>= 0.60)
    gc_bull = np.linspace(4.0, 8.0, t_len)
    ma_bull = pd.Series(gc_bull).rolling(60, min_periods=10).mean().values
    w_bull = score_to_target_weights(score, vol, us_ret, target_vol=0.20, min_hold_days=5, gc=gc_bull, ma60=ma_bull)
    assert float(np.mean(w_bull[100:])) >= 0.60, f"Bull gold sizing too timid: {np.mean(w_bull[100:]):.2f}"
    # Bear regime: gc < ma60 -> max weight must stay defensive (<= 0.45)
    gc_bear = np.linspace(8.0, 4.0, t_len)
    ma_bear = pd.Series(gc_bear).rolling(60, min_periods=10).mean().values
    w_bear = score_to_target_weights(score, vol, us_ret, target_vol=0.20, min_hold_days=5, gc=gc_bear, ma60=ma_bear)
    assert float(np.max(w_bear[100:])) <= 0.45, f"Bear gold sizing not defensive: {np.max(w_bear[100:]):.2f}"


def test_bond_duration_buffer_rank_works():
    codes = ["B0", "B1", "B2", "511360.SH", "511880.SH"]
    dates = pd.bdate_range("2024-01-01", periods=80).strftime("%Y-%m-%d").tolist()
    px = np.ones((5, 80))
    panel = {
        "cfg": {"harbor_short_code": "511360.SH", "harbor_cash_code": "511880.SH", "rules": {"vol_spike_ratio": 2.2}},
        "codes": codes, "dates": dates,
        "hfq_open": pd.DataFrame(px.T, index=dates, columns=codes),
        "hfq_close": pd.DataFrame(px.T, index=dates, columns=codes),
        "tradable_mask": np.ones((5, 80), dtype=bool),
    }
    # B2 is held and ranked #3 (<= buffer_rank=3) -> MUST stay held over #2 B1!
    scores = np.array([10.0, 8.0, 7.0, 1.0, 0.0])
    w, _, _ = compute_target_weights_4a(scores, panel, 70, held_set={2}, top_k=2, buffer_rank=3, vol_shield=False)
    assert w[2] > 0.4 and w[0] > 0.4 and w[1] == 0.0, f"buffer_rank failed: {w}"


def test_mcp_stdio_windows_cmd_and_initialized_handshake():
    """Ensure Windows backslash paths survive and notifications/initialized is sent."""
    src = MCPFinanceDataSource(transport="stdio", command=r"C:\tools\mcp\server.exe --flag")
    assert "C:\\tools\\mcp\\server.exe" in shlex.split(src.command, posix=False)
    captured = {}

    def _fake_run(cmd, input, **kwargs):
        captured["cmd"] = cmd
        captured["input"] = input
        m = MagicMock()
        m.returncode = 0
        m.stdout = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"rows": []}}) + "\n"
        return m

    with patch("core_platform.data_sources.mcp_source.subprocess.run", side_effect=_fake_run):
        src._call_stdio({"code": "510300.SH"})
    lines = [json.loads(l) for l in captured["input"].strip().splitlines()]
    methods = [l.get("method") for l in lines]
    assert methods == ["initialize", "notifications/initialized", "tools/call"], f"Bad MCP handshake: {methods}"
