"""Market-rule safety tests for all newly built specialist tracks."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.paper_broker import PaperBroker
from tracks.all_weather.backtest import project_box_simplex
from tracks.ashare_stocks.backtest import _limit_pct_for_code
from tracks.gold_macro.data_fetcher import align_us_to_cn_strict_causal


def test_gold_us_to_cn_strict_timezone_lag():
    us_df = pd.DataFrame({
        "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
        "raw_close": [2000.0, 2050.0, 2100.0],
    })
    cn_dates = ["2024-01-03", "2024-01-04", "2024-01-05"]
    aligned = align_us_to_cn_strict_causal(us_df, cn_dates, "raw_close")
    # CN 2024-01-03 close MUST use US 2024-01-02 (2000.0), NEVER US 2024-01-03 (2050.0)!
    assert aligned.loc["2024-01-03"] == 2000.0
    assert aligned.loc["2024-01-04"] == 2050.0
    assert aligned.loc["2024-01-05"] == 2100.0

    # Violently mutate US 2024-01-03 -> CN 2024-01-03 MUST be unchanged!
    us_mut = us_df.copy()
    us_mut.loc[1, "raw_close"] = 9999.0
    aligned_mut = align_us_to_cn_strict_causal(us_mut, cn_dates, "raw_close")
    assert aligned_mut.loc["2024-01-03"] == 2000.0


def test_ashare_board_limit_rules():
    assert _limit_pct_for_code("600519.SH") == 0.10
    assert _limit_pct_for_code("000858.SZ") == 0.10
    assert _limit_pct_for_code("300750.SZ") == 0.20
    assert _limit_pct_for_code("688981.SH") == 0.20


def test_all_weather_box_simplex_fence():
    w_min = np.array([0.05, 0.05, 0.15, 0.05, 0.05])
    w_max = np.array([0.35, 0.35, 0.55, 0.30, 0.50])
    for extreme in (
        np.array([5.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.1, 0.1, 2.0, 0.9, -0.5]),
        np.array([0.2, 0.2, 0.35, 0.15, 0.10]),
    ):
        proj = project_box_simplex(extreme, w_min, w_max)
        assert abs(proj.sum() - 1.0) < 1e-6, f"sum={proj.sum()}"
        assert np.all(proj >= w_min - 1e-6), f"below min: {proj}"
        assert np.all(proj <= w_max + 1e-6), f"above max: {proj}"


def test_fund_dca_min_hold_30_days_lock():
    with tempfile.TemporaryDirectory() as tmp:
        broker = PaperBroker(base_dir=Path(tmp), default_capital=10000.0)
        rules = MarketRules(t_plus=2, lot_size=1, buy_fee_rate=0.0, sell_fee_rate=0.0, slippage_rate=0.0, min_hold_days=30)
        sig1 = TrackSignal(
            track_id="fund_test", track_name="Test Fund", signal_date="2026-01-05",
            execute_timing="same_day_close", market_rules=rules,
            target_weights={"000051.OF": 1.0},
            candidate_scores=[CandidateScore("000051.OF", "沪深300联接", "权益", 1.0, 1, 1.0)],
            ensemble_formulas=[], ensemble_explanations=[], summary_text="buy",
        )
        st1, tr1 = broker.apply_signal(sig1)
        assert len(tr1) == 1 and "000051.OF" in st1.positions

        # Try to sell only 10 days later -> MUST be blocked by 30-day lock!
        sig2 = TrackSignal(
            track_id="fund_test", track_name="Test Fund", signal_date="2026-01-15",
            execute_timing="same_day_close", market_rules=rules,
            target_weights={"000171.OF": 1.0},
            candidate_scores=[
                CandidateScore("000051.OF", "沪深300联接", "权益", 0.0, 2, 1.0),
                CandidateScore("000171.OF", "易方达债基", "固收", 1.0, 1, 1.0),
            ],
            ensemble_formulas=[], ensemble_explanations=[], summary_text="switch",
        )
        st2, tr2 = broker.apply_signal(sig2)
        assert "000051.OF" in st2.positions, "Position sold before 30-day lock expired!"
        assert len(tr2) == 0

        # 35 days later -> sell MUST succeed!
        sig3 = TrackSignal(
            track_id="fund_test", track_name="Test Fund", signal_date="2026-02-10",
            execute_timing="same_day_close", market_rules=rules,
            target_weights={"000171.OF": 1.0},
            candidate_scores=[
                CandidateScore("000051.OF", "沪深300联接", "权益", 0.0, 2, 1.0),
                CandidateScore("000171.OF", "易方达债基", "固收", 1.0, 1, 1.0),
            ],
            ensemble_formulas=[], ensemble_explanations=[], summary_text="switch allowed",
        )
        st3, tr3 = broker.apply_signal(sig3)
        assert "000051.OF" not in st3.positions and "000171.OF" in st3.positions


def test_backtester_zero_1bar_execution_leak():
    """Strict causal execution invariant: mutating future bars (> t_cut) MUST leave nav[:k_cut+1] 100% identical,
    AND a same-day intraday-return oracle MUST NOT earn superhuman profits via a 1-bar peek!
    """
    from tracks.us_hk_etf.backtest import simulate_us_rotation
    from tracks.gold_macro.backtest import simulate_gold_timing
    from tracks.fund_dca.backtest import simulate_fund_rotation

    t_len = 140
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-01", periods=t_len).strftime("%Y-%m-%d").tolist()

    # 1) US ETF rotation prefix invariance & oracle test
    codes = ["SPY", "QQQ", "GLD", "TLT", "IEF", "KWEB", "SHY"]
    rets = rng.normal(0.0, 0.02, size=(len(codes), t_len))
    rets[-1] = 0.0001  # SHY flat
    opens = 100.0 * np.exp(np.cumsum(rets, axis=1))
    closes = opens * np.exp(rng.normal(0.0, 0.015, size=(len(codes), t_len)))
    oracle = (closes / opens) - 1.0  # Intraday return on bar t (only leaks if cur_w updated BEFORE earning!)

    def _make_us_panel(op, cl, orc):
        return {
            "cfg": {
                "codes": codes, "risky_codes": codes[:-1], "harbor_cash_code": "SHY",
                "rules": {"vix_panic_threshold": 35.0, "buy_fee_rate": 0.0, "slippage_rate": 0.0, "initial_capital": 20000.0},
            },
            "codes": codes, "names": {c: c for c in codes}, "dates": dates,
            "hfq_open": pd.DataFrame(op.T, index=dates, columns=codes),
            "hfq_close": pd.DataFrame(cl.T, index=dates, columns=codes),
            "raw_open": pd.DataFrame(op.T, index=dates, columns=codes),
            "vix": np.full(t_len, 15.0),
        }

    p_base = _make_us_panel(opens, closes, oracle)
    nav_base = simulate_us_rotation(oracle, p_base, 0, t_len - 1, rebalance_freq="daily")["nav"].values
    # Mutate strictly AFTER bar 80
    op_m, cl_m = opens.copy(), closes.copy()
    op_m[:, 81:] *= 5.0
    cl_m[:, 81:] *= 0.2
    p_mut = _make_us_panel(op_m, cl_m, oracle)
    nav_mut = simulate_us_rotation(oracle, p_mut, 0, t_len - 1, rebalance_freq="daily")["nav"].values
    assert np.allclose(nav_base[:81], nav_mut[:81], atol=1e-12), "US ETF backtester leaked future bars!"

    # Intraday oracle test with independent noise open->next_open MUST stay near ~1.0 (not 2x+!)
    assert nav_base[-1] < 1.6, f"Possible 1-bar execution leak! Oracle nav[-1]={nav_base[-1]:.3f}"

    # 2) Gold Macro prefix invariance
    g_op = 5.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=t_len)))
    g_cl = g_op * np.exp(rng.normal(0.0, 0.01, size=t_len))
    c_cl = 100.0 * np.exp(np.cumsum(np.full(t_len, 0.0001)))
    sc_g = rng.normal(0.0, 1.0, size=t_len)

    def _make_g_panel(op, cl):
        return {
            "cfg": {"primary_code": "518880.SH", "rules": {"buy_fee_rate": 0.0, "slippage_rate": 0.0, "target_vol": 0.14, "overnight_jump_cap": 0.03, "initial_capital": 100000.0}},
            "dates": dates, "gold_hfq_open": op, "gold_hfq_close": cl, "gold_raw_open": op,
            "cash_hfq_close": c_cl, "cash_raw_close": c_cl, "us_gc": np.full(t_len, 2000.0),
        }

    gn1 = simulate_gold_timing(sc_g, _make_g_panel(g_op, g_cl), 0, t_len - 1)["nav"].values
    gop_m, gcl_m = g_op.copy(), g_cl.copy()
    gop_m[81:] *= 4.0; gcl_m[81:] *= 4.0
    gn2 = simulate_gold_timing(sc_g, _make_g_panel(gop_m, gcl_m), 0, t_len - 1)["nav"].values
    assert np.allclose(gn1[:81], gn2[:81], atol=1e-12), "Gold backtester leaked future bars!"

    # 3) Fund DCA prefix invariance
    f_codes = ["F0", "F1", "F2", "F3"]
    f_cl = 1.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(4, t_len)), axis=1))
    f_sc = rng.normal(0.0, 1.0, size=(4, t_len))
    f_mask = np.ones((4, t_len), dtype=bool)

    def _make_f_panel(cl):
        return {
            "cfg": {"rules": {"buy_fee_rate": 0.0, "initial_capital": 100000.0}},
            "codes": f_codes, "names": {c: c for c in f_codes}, "dates": dates,
            "hfq_close": pd.DataFrame(cl.T, index=dates, columns=f_codes),
            "raw_close": pd.DataFrame(cl.T, index=dates, columns=f_codes),
            "tradable_mask": f_mask,
        }

    fn1 = simulate_fund_rotation(f_sc, _make_f_panel(f_cl), 0, t_len - 1)["nav"].values
    fcl_m = f_cl.copy(); fcl_m[:, 81:] *= 3.0
    fn2 = simulate_fund_rotation(f_sc, _make_f_panel(fcl_m), 0, t_len - 1)["nav"].values
    assert np.allclose(fn1[:81], fn2[:81], atol=1e-12), "Fund DCA backtester leaked future bars!"

    # 4) Track 1A (etf_global_macro) prefix invariance
    from tracks.etf_global_macro.backtest import simulate_rotation_weights
    e_codes = ["510300.SH", "513100.SH", "518880.SH", "511260.SH", "511880.SH"]
    e_op = 2.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(5, t_len)), axis=1))
    e_cl = e_op * np.exp(rng.normal(0.0, 0.005, size=(5, t_len)))
    e_sc = rng.normal(0.0, 1.0, size=(5, t_len))

    def _make_1a(op, cl):
        return {
            "cfg": {
                "risky_codes": e_codes[:3], "harbor_bond_code": "511260.SH", "harbor_cash_code": "511880.SH",
                "qdii_codes": ["513100.SH"],
                "rules": {"buy_fee_rate": 0.0, "slippage_rate": 0.0, "max_qdii_premium": 0.03, "initial_capital": 100000.0},
            },
            "codes": e_codes, "names": {c: c for c in e_codes}, "dates": dates,
            "is_qdii": {c: c == "513100.SH" for c in e_codes},
            "max_prem": {c: 0.03 if c == "513100.SH" else None for c in e_codes},
            "hfq_open": pd.DataFrame(op.T, index=dates, columns=e_codes),
            "hfq_close": pd.DataFrame(cl.T, index=dates, columns=e_codes),
            "raw_open": pd.DataFrame(op.T, index=dates, columns=e_codes),
            "premium_rate": pd.DataFrame(np.zeros((t_len, 5)), index=dates, columns=e_codes),
            "tradable_mask": np.ones((5, t_len), dtype=bool),
        }

    n1a = simulate_rotation_weights(e_sc, _make_1a(e_op, e_cl), 0, t_len - 1, rebalance_freq="daily")["nav"].values
    eo_m, ec_m = e_op.copy(), e_cl.copy(); eo_m[:, 81:] *= 4.0; ec_m[:, 81:] *= 4.0
    n1a_m = simulate_rotation_weights(e_sc, _make_1a(eo_m, ec_m), 0, t_len - 1, rebalance_freq="daily")["nav"].values
    assert np.allclose(n1a[:79], n1a_m[:79], atol=1e-12), "Track 1A backtester leaked future bars!"

    # 5) Track 1B (etf_sector_cn) prefix invariance
    from tracks.etf_sector_cn.backtest import simulate_sector_rotation
    s_codes = ["510300.SH", "512000.SH", "512480.SH", "511880.SH"]
    op4, cl4, sc4 = e_op[:4], e_cl[:4], e_sc[:4]
    om4, cm4 = eo_m[:4], ec_m[:4]
    def _make_1b(op, cl):
        return {
            "cfg": {
                "benchmark_code": "510300.SH", "sector_codes": ["512000.SH", "512480.SH"], "harbor_cash_code": "511880.SH",
                "rules": {"buy_fee_rate": 0.0, "slippage_rate": 0.0, "regime_ma_window": 20, "breadth_ma_window": 10, "initial_capital": 100000.0},
            },
            "codes": s_codes, "names": {c: c for c in s_codes}, "dates": dates,
            "hfq_open": pd.DataFrame(op.T, index=dates, columns=s_codes),
            "hfq_close": pd.DataFrame(cl.T, index=dates, columns=s_codes),
            "raw_open": pd.DataFrame(op.T, index=dates, columns=s_codes),
            "tradable_mask": np.ones((4, t_len), dtype=bool),
        }

    n1b = simulate_sector_rotation(sc4, _make_1b(op4, cl4), 0, t_len - 1, top_k=1, buffer_rank=1, rebalance_freq="daily")["nav"].values
    n1b_m = simulate_sector_rotation(sc4, _make_1b(om4, cm4), 0, t_len - 1, top_k=1, buffer_rank=1, rebalance_freq="daily")["nav"].values
    assert np.allclose(n1b[:79], n1b_m[:79], atol=1e-12), "Track 1B backtester leaked future bars!"

    # 6) Track 3 (ashare_stocks) prefix invariance
    from tracks.ashare_stocks.backtest import simulate_ashare_portfolio
    a_codes = [f"6000{i:02d}.SH" for i in range(4)]
    a_op = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(4, t_len)), axis=1))
    def _make_3(op):
        return {
            "cfg": {"rules": {"buy_fee_rate": 0.0, "sell_fee_rate": 0.0, "slippage_rate": 0.0, "initial_capital": 100000.0, "lot_size": 100}},
            "codes": a_codes, "names": {c: c for c in a_codes}, "industries": {c: f"I{i}" for i, c in enumerate(a_codes)},
            "dates": dates, "tradable_mask": np.ones((4, t_len), dtype=bool),
            "hfq_open": op, "hfq_close": op, "raw_open": op, "raw_close": op,
            "volume_lots": np.full((4, t_len), 10000.0), "pe": np.full((4, t_len), 15.0), "pb": np.full((4, t_len), 2.0),
            "bm_hfq_close": np.full(t_len, 4.0), "bm_hfq_open": np.full(t_len, 4.0), "cash_hfq_close": np.full(t_len, 100.0),
        }
    ao_m = a_op.copy(); ao_m[:, 81:] *= 3.0
    n3 = simulate_ashare_portfolio(sc4, _make_3(a_op), 0, t_len - 1, top_k=2, buffer_rank=2)["nav"].values
    n3_m = simulate_ashare_portfolio(sc4, _make_3(ao_m), 0, t_len - 1, top_k=2, buffer_rank=2)["nav"].values
    assert np.allclose(n3[:81], n3_m[:81], atol=1e-12), "Track 3 backtester leaked future bars!"

    # 7) Track 4A (bond_duration) prefix invariance
    from tracks.bond_duration.backtest import simulate_bond_rotation
    b_codes = ["511010.SH", "511260.SH", "511360.SH", "511880.SH"]
    def _make_4a(op, cl):
        return {
            "cfg": {"harbor_short_code": "511360.SH", "harbor_cash_code": "511880.SH", "rules": {"buy_fee_rate": 0.0, "slippage_rate": 0.0, "vol_spike_ratio": 2.2, "initial_capital": 100000.0}},
            "codes": b_codes, "names": {c: c for c in b_codes}, "dates": dates,
            "hfq_open": pd.DataFrame(op.T, index=dates, columns=b_codes),
            "hfq_close": pd.DataFrame(cl.T, index=dates, columns=b_codes),
            "raw_open": pd.DataFrame(op.T, index=dates, columns=b_codes),
            "tradable_mask": np.ones((4, t_len), dtype=bool),
        }
    n4a = simulate_bond_rotation(sc4, _make_4a(op4, cl4), 0, t_len - 1, top_k=2, min_hold_days=1)["nav"].values
    n4a_m = simulate_bond_rotation(sc4, _make_4a(om4, cm4), 0, t_len - 1, top_k=2, min_hold_days=1)["nav"].values
    assert np.allclose(n4a[:81], n4a_m[:81], atol=1e-12), "Track 4A backtester leaked future bars!"

    # 8) Track 4B (cb_enhance) prefix invariance
    from tracks.cb_enhance.backtest import simulate_cb_portfolio
    def _make_4b(op):
        return {
            "cfg": {"rules": {"buy_fee_rate": 0.0, "slippage_rate": 0.0, "initial_capital": 100000.0, "lot_size": 10}},
            "codes": a_codes, "names": {c: c for c in a_codes}, "dates": dates,
            "cb_open": op, "cb_close": op, "double_low": op,
            "tradable_mask": np.ones((4, t_len), dtype=bool), "risk_blocked": np.zeros((4, t_len), dtype=bool),
            "cash_hfq_close": np.full(t_len, 100.0),
        }
    n4b = simulate_cb_portfolio(sc4, _make_4b(a_op), 0, t_len - 1, top_k=2, buffer_rank=2)["nav"].values
    n4b_m = simulate_cb_portfolio(sc4, _make_4b(ao_m), 0, t_len - 1, top_k=2, buffer_rank=2)["nav"].values
    assert np.allclose(n4b[:81], n4b_m[:81], atol=1e-12), "Track 4B backtester leaked future bars!"

    # 9) Track 5B (all_weather) prefix invariance
    from tracks.all_weather.backtest import simulate_all_weather
    aw_codes = ["A", "B", "C", "D"]
    def _make_5b(op, cl):
        return {
            "cfg": {"qdii_code": "D", "cash_code": "C", "rules": {"buy_fee_rate": 0.0, "slippage_rate": 0.0, "max_qdii_premium": 0.03, "drift_threshold": 0.05, "rebalance_period_days": 20, "initial_capital": 100000.0}},
            "codes": aw_codes, "names": {c: c for c in aw_codes}, "dates": dates,
            "hfq_open": pd.DataFrame(op.T, index=dates, columns=aw_codes),
            "hfq_close": pd.DataFrame(cl.T, index=dates, columns=aw_codes),
            "raw_open": pd.DataFrame(op.T, index=dates, columns=aw_codes),
            "premium_rate": pd.DataFrame(np.zeros((t_len, 4)), index=dates, columns=aw_codes),
            "w_min": np.full(4, 0.1), "w_max": np.full(4, 0.5),
        }
    n5b = simulate_all_weather(sc4, _make_5b(op4, cl4), 0, t_len - 1)["nav"].values
    n5b_m = simulate_all_weather(sc4, _make_5b(om4, cm4), 0, t_len - 1)["nav"].values
    assert np.allclose(n5b[:81], n5b_m[:81], atol=1e-12), "Track 5B backtester leaked future bars!"
