"""Tests for P2 beginner productization: capital & 免五 simulator, compliance alerts,
drawdown circuit breaker, tiered starter portfolios, and unified brief formatting.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from core_platform.beginner_advisor import (
    build_starter_portfolios,
    evaluate_drawdown_circuit_breaker,
    get_track_compliance_alerts,
    simulate_real_capital_plan,
)
from core_platform.paths import SIGNALS_DIR


def _load_sig(track_id: str) -> dict:
    return json.loads((SIGNALS_DIR / f"{track_id}_latest.json").read_text(encoding="utf-8"))


def test_real_capital_simulator_m5_drag_and_low_price_substitute():
    sig_aw = _load_sig("all_weather")
    tm = {"ann_return": 0.085, "sharpe": 1.39, "max_drawdown": -0.052, "ann_turnover": 6.0}

    # ¥50,000 non-免五 raw ETFs vs 免五 vs low-price substitutes
    p_non_m5 = simulate_real_capital_plan(sig_aw, capital=50_000, m5_waived=False, comm_rate=0.0002, test_metrics=tm, use_low_price_sub=False)
    p_m5 = simulate_real_capital_plan(sig_aw, capital=50_000, m5_waived=True, comm_rate=0.0002, test_metrics=tm, use_low_price_sub=False)
    p_sub = simulate_real_capital_plan(sig_aw, capital=50_000, m5_waived=False, comm_rate=0.0002, test_metrics=tm, use_low_price_sub=True)

    assert p_non_m5["single_m5_extra"] > 0.0
    assert p_m5["single_m5_extra"] == 0.0
    assert p_non_m5["extra_m5_yr"] > p_m5["extra_m5_yr"]
    assert p_non_m5["est_real_ann_return"] < p_m5["est_real_ann_return"]
    # Low-price substitute must eliminate ¥13k/¥10k lot waste and markedly raise utilization
    assert p_sub["sub_used_count"] >= 1
    assert p_sub["cash_utilization"] > p_non_m5["cash_utilization"] + 0.15


def test_real_capital_simulator_unaffordable_warning():
    # Deterministic signal containing 511260.SH (~¥13,476 per 100-share lot)
    sig_1a = {
        "track_id": "etf_global_macro",
        "track_name": "方案1A · 全球大类核心ETF轮动专线",
        "signal_date": "2026-12-24",
        "target_weights": {"511260.SH": 0.5, "510300.SH": 0.5},
        "candidate_scores": [
            {"code": "511260.SH", "name": "十年国债ETF", "category": "固收避险", "score": 0.0, "rank": 1, "raw_close": 134.76, "risk_status": "PASS", "note": "固收避险港湾"},
            {"code": "510300.SH", "name": "沪深300ETF", "category": "A股宽基", "score": 0.8, "rank": 2, "raw_close": 4.05, "risk_status": "PASS", "note": "入选"},
        ],
        "market_rules": {"lot_size": 100, "buy_fee_rate": 0.0002, "sell_fee_rate": 0.0002, "slippage_rate": 0.0001},
    }
    # 511260.SH is ~¥13,476 per 100-share lot -> ¥8,000 cannot buy 1 lot without sub!
    plan = simulate_real_capital_plan(sig_1a, capital=8_000, m5_waived=False, use_low_price_sub=False)
    assert len(plan["unaffordable_items"]) >= 1
    assert plan["verdict_level"] in ("warning", "error")


def test_compliance_alerts_cover_cb_qdii_and_ashare_gate():
    cb_alerts = get_track_compliance_alerts("cb_enhance", sig=_load_sig("cb_enhance"), audit_checks={"deployment_gate": {"status": "RESEARCH_ONLY", "reason": "样本受限"}})
    assert any("2年" in a["title"] and "10万" in a["title"] for a in cb_alerts)
    assert any(a["tag"] == "研究实验" for a in cb_alerts)

    qdii_alerts = get_track_compliance_alerts("etf_global_macro", sig=_load_sig("etf_global_macro"))
    assert any(a["tag"] == "QDII溢价红线" and a["level"] == "error" for a in qdii_alerts)

    ashare_alerts = get_track_compliance_alerts("ashare_stocks", sig=_load_sig("ashare_stocks"), audit_checks={"deployment_gate": {"status": "USE_BASELINE", "reason": "WF落后"}})
    assert any(a["tag"] == "门控禁投" and a["level"] == "error" for a in ashare_alerts)
    assert any("100 股" in a["title"] for a in ashare_alerts)


def test_drawdown_circuit_breaker_triggers_normal_yellow_red(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()

    def _mk_run(tid: str, navs: list[float]):
        rd = runs_dir / f"20261225_000000_{tid}_s42"
        rd.mkdir(parents=True)
        dates = pd.date_range("2025-01-01", periods=len(navs), freq="B").strftime("%Y-%m-%d")
        pd.DataFrame({"date": dates, "nav_AI": navs}).to_csv(rd / "daily_nav.csv", index=False)

    _mk_run("etf_global_macro", [1.0, 1.10, 1.08])     # -1.8% -> NORMAL
    _mk_run("etf_sector_cn", [1.0, 1.20, 1.08])        # -10.0% -> YELLOW_WARN (>= 8%)
    _mk_run("gold_macro", [1.0, 1.30, 1.05])           # -19.2% -> RED_HALT (>= 15%)
    _mk_run("bond_duration", [1.0, 1.10, 1.04])        # -5.5% -> YELLOW_WARN for defensive bond (>= 4%)

    fake_tracks = {
        k: SimpleNamespace(track_name=k)
        for k in ("etf_global_macro", "etf_sector_cn", "gold_macro", "bond_duration")
    }
    res = evaluate_drawdown_circuit_breaker(fake_tracks, runs_dir=runs_dir, paper_dir=paper_dir, warn_dd=0.08, halt_dd=0.15)
    by_id = {x["track_id"]: x["status"] for x in res["items"]}

    assert by_id["etf_global_macro"] == "NORMAL"
    assert by_id["etf_sector_cn"] == "YELLOW_WARN"
    assert by_id["gold_macro"] == "RED_HALT"
    assert by_id["bond_duration"] == "YELLOW_WARN"
    assert res["overall_status"] == "RED_HALT"
    assert res["warn_count"] == 2
    assert res["halt_count"] == 1


def test_starter_portfolios_merge_weights_and_zero_fee_alipay():
    sigs = {tid: _load_sig(tid) for tid in ("all_weather", "etf_global_macro", "fund_dca")}
    starters = build_starter_portfolios(sigs, capital_alipay=30_000, capital_stock=100_000, m5_waived=False, use_low_price_sub=True)

    t1 = starters["alipay_1_5w"]
    assert t1["total_buy_fee"] == 0.0
    assert abs(sum(r["目标配比"] for r in t1["orders"]) - 1.0) < 1e-4

    t2 = starters["stock_5_20w"]
    orders = t2["plan"]["orders"]
    assert len(orders) >= 2
    assert abs(sum(r["目标权重"] for r in orders) - 1.0) < 0.01
    assert t2["compare_raw_vs_sub"]["sub_utilization"] >= t2["compare_raw_vs_sub"]["raw_etf_utilization"]


def test_beginner_glossary_completeness_and_search():
    from core_platform.glossary import GLOSSARY_CATEGORIES, GLOSSARY_TERMS, get_terms_by_keys, search_glossary

    assert len(GLOSSARY_TERMS) >= 20
    for item in GLOSSARY_TERMS:
        assert item.term and item.short and item.analogy and item.action_tip
        assert item.category in GLOSSARY_CATEGORIES

    # Key beginner terms requested by user must match cleanly
    for q in ("免五", "免5", "整手", "100股", "QDII", "夏普", "回撤", "C类", "强赎"):
        hits = search_glossary(q)
        assert len(hits) >= 1, f"Glossary search returned no results for '{q}'"

    picked = get_terms_by_keys(["m5", "lot_size", "low_price_sub"])
    assert [p.key for p in picked] == ["m5", "lot_size", "low_price_sub"]

