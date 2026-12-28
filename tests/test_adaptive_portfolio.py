"""Unit tests for the multi-track adaptive portfolio recommender."""
from __future__ import annotations

from core_platform.beginner_advisor import (
    build_adaptive_portfolio,
    evaluate_holdings_action_plan,
)


def _sample_signals() -> dict[str, dict]:
    return {
        "etf_global_macro": {
            "track_id": "etf_global_macro",
            "track_name": "方案1A · 全球大类核心ETF轮动专线",
            "signal_date": "2026-12-24",
            "regime_status": "DEFENSIVE",
            "target_weights": {"510880.SH": 0.50, "511260.SH": 0.50},
            "candidate_scores": [
                {"code": "510880.SH", "name": "红利ETF", "raw_close": 3.0, "risk_status": "PASS"},
                {"code": "511260.SH", "name": "十年国债ETF", "raw_close": 135.0, "risk_status": "PASS"},
                {"code": "513100.SH", "name": "纳指ETF", "raw_close": 1.6, "risk_status": "BLOCKED", "note": "QDII溢价+15.0%"},
            ],
            "metadata": {"currency": "CNY", "deployment_status": "DEPLOY_AI"},
        },
        "etf_sector_cn": {
            "track_id": "etf_sector_cn",
            "track_name": "方案1B · A股一级行业主题ETF轮动专线",
            "signal_date": "2026-12-24",
            "regime_status": "BEAR_CASH",
            "target_weights": {"511880.SH": 1.0},
            "candidate_scores": [{"code": "511880.SH", "name": "银华日利ETF", "raw_close": 101.0, "risk_status": "PASS"}],
            "metadata": {"currency": "CNY", "deployment_status": "BASELINE_RECOMMENDED"},
        },
        "gold_macro": {
            "track_id": "gold_macro",
            "track_name": "方案2 · 黄金ETF跨市场宏观择时专线",
            "signal_date": "2026-12-24",
            "regime_status": "DEFENSIVE",
            "target_weights": {"518880.SH": 0.20, "511880.SH": 0.80},
            "candidate_scores": [
                {"code": "518880.SH", "name": "黄金ETF", "raw_close": 6.0, "risk_status": "PASS"},
                {"code": "511880.SH", "name": "银华日利ETF", "raw_close": 101.0, "risk_status": "PASS"},
            ],
            "metadata": {"currency": "CNY", "deployment_status": "DEPLOY_AI"},
        },
        "bond_duration": {
            "track_id": "bond_duration",
            "track_name": "方案4A · 债券ETF久期轮动专线",
            "signal_date": "2026-12-24",
            "regime_status": "NORMAL",
            "target_weights": {"511260.SH": 0.50, "511520.SH": 0.50},
            "candidate_scores": [
                {"code": "511260.SH", "name": "十年国债ETF", "raw_close": 135.0, "risk_status": "PASS"},
                {"code": "511520.SH", "name": "政金债券ETF", "raw_close": 110.0, "risk_status": "PASS"},
            ],
            "metadata": {"currency": "CNY", "deployment_status": "DEPLOY_AI"},
        },
        "cb_enhance": {
            "track_id": "cb_enhance",
            "track_name": "方案4B · 可转债双低增强 [研究实验]",
            "signal_date": "2026-12-24",
            "regime_status": "DEFENSIVE",
            "target_weights": {"113627.SH": 1.0},
            "candidate_scores": [{"code": "113627.SH", "name": "示例转债", "raw_close": 120.0, "risk_status": "PASS"}],
            "metadata": {"currency": "CNY", "deployment_status": "RESEARCH_ONLY"},
        },
        "fund_dca": {
            "track_id": "fund_dca",
            "track_name": "方案4C · 场外公募基金智能定投增强专线",
            "signal_date": "2026-12-24",
            "regime_status": "NORMAL",
            "market_rules": {
                "t_plus": 2,
                "lot_size": 1,
                "buy_fee_rate": 0.0005,
                "sell_fee_rate": 0.0,
                "slippage_rate": 0.0,
                "min_hold_days": 30,
                "buy_fee_by_code": {
                    "000171.OF": 0.0008, "007467.OF": 0.0, "001595.OF": 0.0,
                    "000051.OF": 0.0012, "000216.OF": 0.0012,
                },
                "sell_fee_by_code": {
                    "000171.OF": 0.005, "007467.OF": 0.0, "001595.OF": 0.0,
                    "000051.OF": 0.005, "000216.OF": 0.005,
                },
            },
            "target_weights": {
                "000171.OF": 0.35, "007467.OF": 0.30, "001595.OF": 0.17,
                "000051.OF": 0.12, "000216.OF": 0.06,
            },
            "candidate_scores": [
                {"code": "000171.OF", "name": "易方达裕丰回报债A", "category": "稳健固收", "raw_close": 1.9, "risk_status": "PASS"},
                {"code": "007467.OF", "name": "红利低波联接C", "category": "红利防守", "raw_close": 1.6, "risk_status": "PASS"},
                {"code": "001595.OF", "name": "银行联接C", "category": "高息金融", "raw_close": 1.9, "risk_status": "PASS"},
                {"code": "000051.OF", "name": "华夏沪深300联接A", "category": "A股宽基", "raw_close": 1.5, "risk_status": "PASS"},
                {"code": "000216.OF", "name": "华安黄金联接A", "category": "黄金避险", "raw_close": 2.7, "risk_status": "PASS"},
                {"code": "040046.OF", "name": "华安纳斯达克100联接A", "category": "美股QDII", "raw_close": 7.6, "risk_status": "BLOCKED", "note": "暂停申购"},
            ],
            "metadata": {
                "currency": "CNY",
                "deployment_status": "DEPLOY_AI",
                "dca_plan": [
                    {"代码": "000171.OF", "近1年净值分位": "7%", "建议定投系数": "1.90x"},
                    {"代码": "007467.OF", "近1年净值分位": "91%", "建议定投系数": "0.63x"},
                    {"代码": "001595.OF", "近1年净值分位": "95%", "建议定投系数": "0.57x"},
                    {"代码": "000051.OF", "近1年净值分位": "1%", "建议定投系数": "1.98x"},
                    {"代码": "000216.OF", "近1年净值分位": "5%", "建议定投系数": "1.92x"},
                ],
            },
        },
        "us_hk_etf": {
            "track_id": "us_hk_etf",
            "track_name": "方案5A · 美股/海外核心ETF轮动专线(USD)",
            "signal_date": "2026-12-24",
            "regime_status": "DEFENSIVE",
            "target_weights": {"SHY": 1.0},
            "candidate_scores": [{"code": "SHY", "name": "iShares 1-3Y Treasury", "raw_close": 82.0, "risk_status": "PASS"}],
            "metadata": {"currency": "USD", "deployment_status": "DEPLOY_AI"},
        },
        "all_weather": {
            "track_id": "all_weather",
            "track_name": "方案5B · 家庭全天候多资产动态配置专线",
            "signal_date": "2026-12-24",
            "regime_status": "DEFENSIVE",
            "target_weights": {
                "511260.SH": 0.55, "511880.SH": 0.17, "510300.SH": 0.12,
                "518880.SH": 0.11, "513500.SH": 0.05,
            },
            "candidate_scores": [
                {"code": "511260.SH", "name": "十年国债ETF", "raw_close": 135.0, "risk_status": "PASS"},
                {"code": "511880.SH", "name": "银华日利ETF", "raw_close": 101.0, "risk_status": "PASS"},
                {"code": "510300.SH", "name": "沪深300ETF", "raw_close": 4.0, "risk_status": "PASS"},
                {"code": "518880.SH", "name": "黄金ETF", "raw_close": 6.0, "risk_status": "PASS"},
                {"code": "513500.SH", "name": "标普500ETF", "raw_close": 2.0, "risk_status": "PASS"},
            ],
            "metadata": {"currency": "CNY", "deployment_status": "DEPLOY_AI"},
        },
    }


def _sample_metrics() -> dict[str, dict]:
    return {
        "etf_global_macro": {"ann_return": 0.284, "sharpe": 1.69, "max_drawdown": -0.094, "ann_turnover": 6.0},
        "all_weather": {"ann_return": 0.094, "sharpe": 1.636, "max_drawdown": -0.046, "ann_turnover": 1.2},
        "gold_macro": {"ann_return": 0.155, "sharpe": 1.145, "max_drawdown": -0.099, "ann_turnover": 3.5},
        "bond_duration": {"ann_return": 0.038, "sharpe": 0.795, "max_drawdown": -0.039, "ann_turnover": 2.0},
        "fund_dca": {"ann_return": 0.125, "sharpe": 1.218, "max_drawdown": -0.066, "ann_turnover": 0.5},
        "us_hk_etf": {"ann_return": 0.04, "sharpe": 0.70, "max_drawdown": -0.03, "ann_turnover": 2.0},
    }


def _track_w(res: dict, tid: str) -> float:
    return next((x["weight"] for x in res["selected_tracks"] if x["track_id"] == tid), 0.0)


def test_smooth_capital_shift_and_smart_sub_default():
    sigs, mets = _sample_signals(), _sample_metrics()
    r_10k = build_adaptive_portfolio(sigs, mets, capital=10_000, channel="stock_cn", risk_profile="balanced")
    r_100k = build_adaptive_portfolio(sigs, mets, capital=100_000, channel="stock_cn", risk_profile="balanced")
    r_500k = build_adaptive_portfolio(sigs, mets, capital=500_000, channel="stock_cn", risk_profile="balanced")

    assert r_10k["use_low_price_sub"] is True
    assert r_100k["use_low_price_sub"] is True
    assert r_500k["use_low_price_sub"] is False

    # Bond ballast decreases smoothly while macro rotation & gold expand with capital
    assert _track_w(r_10k, "bond_duration") > _track_w(r_100k, "bond_duration") > _track_w(r_500k, "bond_duration")
    assert _track_w(r_10k, "etf_global_macro") < _track_w(r_100k, "etf_global_macro") < _track_w(r_500k, "etf_global_macro")
    assert _track_w(r_10k, "gold_macro") < _track_w(r_100k, "gold_macro") < _track_w(r_500k, "gold_macro")


def test_alipay_only_c_class_mapping_and_zero_fee():
    sigs, mets = _sample_signals(), _sample_metrics()
    r_c = build_adaptive_portfolio(sigs, mets, capital=30_000, channel="alipay_only", risk_profile="balanced")
    assert r_c["prefer_c_class"] is True
    assert set(r_c["target_weights"].keys()) == {"006497.OF", "005658.OF", "000217.OF", "007467.OF", "001595.OF"}
    assert all(k.endswith(".OF") for k in r_c["target_weights"])
    assert r_c["plan"]["cash_utilization"] >= 0.999
    assert r_c["plan"]["single_rebal_fee"] == 0.0
    assert len(r_c["alipay_dca_rows"]) == 5

    # Above 50k smart default switches off C-class auto-mapping (keeps A/C mix)
    r_a = build_adaptive_portfolio(sigs, mets, capital=80_000, channel="alipay_only", risk_profile="balanced")
    assert r_a["prefer_c_class"] is False
    assert {"000171.OF", "000051.OF", "000216.OF"}.issubset(set(r_a["target_weights"].keys()))
    assert r_a["plan"]["single_rebal_fee"] > 0.0


def test_risk_profile_monotonicity_both_channels():
    sigs, mets = _sample_signals(), _sample_metrics()
    # stock_cn
    sc_c = build_adaptive_portfolio(sigs, mets, capital=100_000, channel="stock_cn", risk_profile="conservative")
    sc_b = build_adaptive_portfolio(sigs, mets, capital=100_000, channel="stock_cn", risk_profile="balanced")
    sc_a = build_adaptive_portfolio(sigs, mets, capital=100_000, channel="stock_cn", risk_profile="aggressive")
    assert _track_w(sc_c, "bond_duration") > _track_w(sc_b, "bond_duration") > _track_w(sc_a, "bond_duration")
    assert _track_w(sc_c, "etf_global_macro") < _track_w(sc_b, "etf_global_macro") < _track_w(sc_a, "etf_global_macro")

    # alipay_only
    al_c = build_adaptive_portfolio(sigs, mets, capital=30_000, channel="alipay_only", risk_profile="conservative")
    al_b = build_adaptive_portfolio(sigs, mets, capital=30_000, channel="alipay_only", risk_profile="balanced")
    al_a = build_adaptive_portfolio(sigs, mets, capital=30_000, channel="alipay_only", risk_profile="aggressive")
    assert al_c["target_weights"]["006497.OF"] > al_b["target_weights"]["006497.OF"] > al_a["target_weights"]["006497.OF"]
    assert al_c["target_weights"]["005658.OF"] < al_b["target_weights"]["005658.OF"] < al_a["target_weights"]["005658.OF"]


def test_gate_and_circuit_breaker_and_usd_filtering():
    sigs, mets = _sample_signals(), _sample_metrics()
    cb = {
        "gold_macro": {"status": "RED_HALT", "current_dd": -0.18},
        "etf_global_macro": {"status": "YELLOW_WARN", "current_dd": -0.095},
        "all_weather": {"status": "NORMAL", "current_dd": -0.01},
        "bond_duration": {"status": "NORMAL", "current_dd": -0.01},
    }
    res_no_cb = build_adaptive_portfolio(sigs, mets, cb_by_track={}, capital=100_000, channel="stock_cn")
    res_cb = build_adaptive_portfolio(sigs, mets, cb_by_track=cb, capital=100_000, channel="stock_cn")

    sel_ids = {x["track_id"] for x in res_cb["selected_tracks"]}
    exc_map = {x["track_id"]: x["reason"] for x in res_cb["excluded_tracks"]}
    assert "gold_macro" not in sel_ids and "熔断" in exc_map["gold_macro"]
    assert "etf_sector_cn" not in sel_ids and "门控" in exc_map["etf_sector_cn"]
    assert "cb_enhance" not in sel_ids and "研究" in exc_map["cb_enhance"]
    assert "us_hk_etf" not in sel_ids and "美元" in exc_map["us_hk_etf"]
    assert _track_w(res_cb, "etf_global_macro") < _track_w(res_no_cb, "etf_global_macro")

    # Enabling overseas USD brings in 5A cleanly
    res_usd = build_adaptive_portfolio(
        sigs, mets, cb_by_track=cb, capital=100_000, channel="stock_cn", include_overseas_usd=True,
    )
    assert "us_hk_etf" in {x["track_id"] for x in res_usd["selected_tracks"]}

    # All eligible tracks halted -> graceful empty verdict
    cb_all_red = {tid: {"status": "RED_HALT", "current_dd": -0.20} for tid in sigs}
    res_empty = build_adaptive_portfolio(sigs, mets, cb_by_track=cb_all_red, capital=50_000, channel="stock_cn")
    assert res_empty["selected_tracks"] == [] and res_empty["target_weights"] == {}
    assert res_empty["plan"]["verdict_level"] == "error"


def test_merged_weights_sources_and_holdings_checkup_integration():
    sigs, mets = _sample_signals(), _sample_metrics()
    res = build_adaptive_portfolio(sigs, mets, capital=100_000, channel="stock_cn", risk_profile="balanced")

    tw = res["target_weights"]
    assert abs(sum(tw.values()) - 1.0) < 1e-6
    assert len(tw) == len(set(tw.keys()))
    # Track weights also sum to 1.0
    assert abs(sum(x["weight"] for x in res["selected_tracks"]) - 1.0) < 1e-3

    # Every order row carries a resolved Chinese source tag (even low-price substitutes!)
    orders = res["plan"]["orders"]
    assert orders
    for o in orders:
        assert o.get("来源专线") and o["来源专线"] != "—" and "方案" in o["来源专线"]

    # Plugging adaptive_sig directly into evaluate_holdings_action_plan works cleanly
    plan_chk = evaluate_holdings_action_plan(
        res["adaptive_sig"],
        [
            {"code": "511260.SH", "value": 40_000.0, "buy_date": "2026-09-01"},
            {"code": "513100.SH", "value": 15_000.0, "buy_date": "2026-09-01"},
        ],
        available_cash=5_000.0,
    )
    assert plan_chk["overall_action"] in ("REBALANCE", "BUY_ONLY", "HOLD", "WAIT_LOCK")
    assert any(s["code"] == "513100.SH" and s["actionable"] for s in plan_chk["sells"])
