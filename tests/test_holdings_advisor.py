"""Unit tests for the real-holdings Sell / Buy / Hold checkup advisor."""
from __future__ import annotations

from pathlib import Path

from core_platform.beginner_advisor import (
    build_alipay_starter_signal,
    build_stock_starter_signal,
    evaluate_holdings_action_plan,
    load_user_holdings,
    save_user_holdings,
)


def _etf_signal(regime: str = "NORMAL") -> dict:
    return {
        "track_id": "etf_global_macro",
        "track_name": "方案1A · 全球大类核心ETF轮动专线",
        "signal_date": "2026-12-24",
        "regime_status": regime,
        "market_rules": {
            "t_plus": 1,
            "lot_size": 100,
            "buy_fee_rate": 0.0002,
            "sell_fee_rate": 0.0002,
            "slippage_rate": 0.0001,
            "min_hold_days": 0,
        },
        "target_weights": {"510880.SH": 0.50, "511260.SH": 0.50},
        "candidate_scores": [
            {"code": "510880.SH", "name": "红利ETF", "raw_close": 3.0, "risk_status": "PASS", "note": "合格"},
            {"code": "511260.SH", "name": "十年国债ETF", "raw_close": 135.0, "risk_status": "PASS", "note": "固收避险"},
            {"code": "513100.SH", "name": "纳指ETF", "raw_close": 1.6, "risk_status": "BLOCKED", "note": "QDII溢价+20.31%"},
        ],
        "metadata": {"currency": "CNY"},
    }


def _fund_signal() -> dict:
    return {
        "track_id": "fund_dca",
        "track_name": "方案4C · 场外公募基金智能定投增强专线",
        "signal_date": "2026-12-24",
        "regime_status": "NORMAL",
        "market_rules": {
            "t_plus": 2,
            "lot_size": 1,
            "buy_fee_rate": 0.0008,
            "sell_fee_rate": 0.0,
            "slippage_rate": 0.0,
            "min_hold_days": 30,
            "buy_fee_by_code": {"000171.OF": 0.0008, "007467.OF": 0.0, "000051.OF": 0.0012},
            "sell_fee_by_code": {"000171.OF": 0.005, "007467.OF": 0.0, "000051.OF": 0.005},
        },
        "target_weights": {"000171.OF": 0.50, "007467.OF": 0.50},
        "candidate_scores": [
            {"code": "000171.OF", "name": "易方达裕丰回报债A", "raw_close": 1.2, "risk_status": "PASS", "note": "合格"},
            {"code": "007467.OF", "name": "红利低波联接C", "raw_close": 1.1, "risk_status": "PASS", "note": "合格"},
            {"code": "000051.OF", "name": "华夏沪深300联接A", "raw_close": 1.3, "risk_status": "PASS", "note": "合格"},
        ],
        "metadata": {"currency": "CNY"},
    }


def test_empty_holdings_returns_empty_verdict():
    plan = evaluate_holdings_action_plan(_etf_signal(), [], available_cash=0.0)
    assert plan["overall_action"] == "EMPTY"
    assert plan["sells"] == [] and plan["buys"] == [] and plan["holds"] == []


def test_hold_within_tolerance_band():
    plan = evaluate_holdings_action_plan(
        _etf_signal(),
        [
            {"code": "510880.SH", "value": 52000.0, "buy_date": "2026-10-01"},
            {"code": "511260.SH", "value": 48000.0, "buy_date": "2026-10-01"},
        ],
        available_cash=0.0,
        drift_threshold=0.05,
    )
    assert plan["overall_action"] == "HOLD"
    assert len(plan["holds"]) == 2 and not plan["sells"] and not plan["buys"]


def test_full_exit_blocked_and_outside_pool_and_t1_guard():
    # Same-day T+1 buy on blocked asset -> deferred!
    p_t1 = evaluate_holdings_action_plan(
        _etf_signal(),
        [{"code": "513100.SH", "value": 20000.0, "buy_date": "2026-12-24"}],
        available_cash=0.0,
    )
    assert p_t1["overall_action"] == "WAIT_LOCK"
    assert len(p_t1["sells"]) == 1
    assert not p_t1["sells"][0]["actionable"]
    assert "T+1" in p_t1["sells"][0]["action_status"]

    # Older outside-pool holding + blocked holding -> actionable sells!
    p_exit = evaluate_holdings_action_plan(
        _etf_signal(),
        [
            {"code": "513100.SH", "value": 30000.0, "buy_date": "2026-10-01"},
            {"code": "512480.SH", "value": 20000.0, "buy_date": "2026-10-01"},
        ],
        available_cash=0.0,
    )
    sell_map = {x["code"]: x for x in p_exit["sells"]}
    assert sell_map["513100.SH"]["actionable"] and "风控拦截" in sell_map["513100.SH"]["reason"]
    assert sell_map["512480.SH"]["actionable"] and "不在本方案推荐池" in sell_map["512480.SH"]["reason"]
    assert len(p_exit["buys"]) == 2


def test_fund_lock_periods_and_a_class_14pct_guard():
    # 1) <7 days -> 1.5% penalty warning, deferred!
    p_lt7 = evaluate_holdings_action_plan(
        _fund_signal(),
        [{"code": "000051.OF", "value": 10000.0, "buy_date": "2026-12-21"}],
    )
    s0 = p_lt7["sells"][0]
    assert not s0["actionable"] and "未满7天" in s0["action_status"]
    assert abs(s0["est_fee"] - 150.0) < 1e-6

    # 2) 7..29 days -> 30d lock warning, deferred!
    p_lt30 = evaluate_holdings_action_plan(
        _fund_signal(),
        [{"code": "000051.OF", "value": 10000.0, "buy_date": "2026-12-04"}],
    )
    s1 = p_lt30["sells"][0]
    assert not s1["actionable"] and "未满30天" in s1["action_status"]

    # 3) A-class held 100d staying in portfolio with 10% overweight (<14% guard) -> HOLD!
    p_guard = evaluate_holdings_action_plan(
        _fund_signal(),
        [
            {"code": "000171.OF", "value": 60000.0, "buy_date": "2026-09-15"},
            {"code": "007467.OF", "value": 40000.0, "buy_date": "2026-09-15"},
        ],
    )
    assert not any(x["code"] == "000171.OF" for x in p_guard["sells"])
    assert any(x["code"] == "000171.OF" and "14% 护栏" in x["reason"] for x in p_guard["holds"])

    # 4) A-class held 100d full exit (target=0) -> actionable sell with <1y redemption fee warning!
    p_lt1y = evaluate_holdings_action_plan(
        _fund_signal(),
        [{"code": "000051.OF", "value": 10000.0, "buy_date": "2026-09-15"}],
    )
    s2 = p_lt1y["sells"][0]
    assert s2["actionable"] and "<1年费" in s2["action_status"]
    assert abs(s2["est_fee"] - 50.0) < 1e-6


def test_exchange_lot_minimum_and_starter_synthetics_and_persistence(tmp_path: Path):
    # Small buy amount insufficient for 1 lot of 511260.SH (¥13,500)
    p_lot = evaluate_holdings_action_plan(
        _etf_signal(),
        [{"code": "510880.SH", "value": 10000.0, "buy_date": "2026-10-01"}],
        available_cash=2000.0,
    )
    b_bond = next(x for x in p_lot["buys"] if x["code"] == "511260.SH")
    assert not b_bond["actionable"] and "不够1手" in b_bond["action_status"]

    # Persistence round-trip + safe key sanitization
    p_saved = save_user_holdings("track/../demo", [{"code": "510880.SH", "value": 12345.6, "buy_date": "2026-10-01"}], 500.0, base_dir=tmp_path)
    assert p_saved.parent == tmp_path
    loaded = load_user_holdings("track/../demo", base_dir=tmp_path)
    assert loaded["available_cash"] == 500.0
    assert loaded["holdings"][0]["code"] == "510880.SH"

    # Synthetic starter signals work seamlessly
    s_ali = build_alipay_starter_signal(_fund_signal())
    assert abs(sum(s_ali["target_weights"].values()) - 1.0) < 1e-6
    s_stk = build_stock_starter_signal(_etf_signal(), _etf_signal())
    assert abs(sum(s_stk["target_weights"].values()) - 1.0) < 1e-4
