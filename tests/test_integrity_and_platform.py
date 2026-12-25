"""Tests for anti-fake-data validator, PaperBroker accounting, Notifier, and MCP adapter."""
from pathlib import Path

import numpy as np
import pandas as pd

from core_platform.contracts import CandidateScore, MarketRules, TrackSignal
from core_platform.data_sources import (
    STANDARD_COLUMNS,
    DataIntegrityValidator,
    MCPFinanceDataSource,
    build_default_registry,
)
from core_platform.notifier import NotificationManager
from core_platform.paper_broker import PaperBroker


def test_integrity_validator_catches_fake_data():
    dates = pd.date_range("2025-01-01", periods=100, freq="B").strftime("%Y-%m-%d").tolist()
    # Flatline fake data should FAIL!
    fake_df = pd.DataFrame({
        "date": dates, "code": "510300.SH",
        "raw_open": 4.0, "raw_high": 4.0, "raw_low": 4.0, "raw_close": 4.0,
        "hfq_open": 4.0, "hfq_high": 4.0, "hfq_low": 4.0, "hfq_close": 4.0,
        "volume_lots": 1000.0, "amount": 400000.0,
        "nav": 4.0, "ljjz": 4.0, "premium_rate": 0.0,
    })[STANDARD_COLUMNS]
    rep = DataIntegrityValidator.validate_etf_df(fake_df, "510300.SH")
    assert not rep["passed"]
    assert any("FLATLINE" in x for x in rep["issues"])

    # Cross-source mismatch should FAIL!
    rng = np.random.default_rng(7)
    close = np.exp(np.cumsum(rng.normal(0.001, 0.01, 100))) * 4.0
    real_like = fake_df.copy()
    real_like["raw_open"] = close; real_like["raw_close"] = close
    real_like["raw_high"] = close * 1.01; real_like["raw_low"] = close * 0.99
    real_like["hfq_open"] = close; real_like["hfq_close"] = close
    real_like["hfq_high"] = close * 1.01; real_like["hfq_low"] = close * 0.99
    bad_ref = pd.DataFrame({"date": dates[-5:], "close": close[-5:] * 1.20})
    rep2 = DataIntegrityValidator.validate_etf_df(real_like, "510300.SH", reference_closes=bad_ref)
    assert not rep2["passed"]
    assert any("CROSS_SOURCE_MISMATCH" in x for x in rep2["issues"])


def test_paper_broker_and_notifier(tmp_path: Path):
    broker = PaperBroker(base_dir=tmp_path / "accounts", default_capital=100_000.0)
    sig = TrackSignal(
        track_id="demo", track_name="测试专线", signal_date="2026-12-24", execute_timing="next_open",
        market_rules=MarketRules(t_plus=1, lot_size=100, buy_fee_rate=0.0002, sell_fee_rate=0.0002, slippage_rate=0.0001),
        target_weights={"510300.SH": 0.5, "518880.SH": 0.5},
        candidate_scores=[
            CandidateScore("510300.SH", "沪深300ETF", "宽基", 0.9, 1, 4.006),
            CandidateScore("518880.SH", "黄金ETF", "避险", 0.8, 2, 7.471),
        ],
        ensemble_formulas=["CS_RANK(TREND_SCORE_20)"],
        ensemble_explanations=["全池横向排名[20日稳步爬坡分]"],
        summary_text="买入沪深300与黄金各50%",
    )
    state, trades = broker.apply_signal(sig)
    assert len(trades) == 2
    assert 99_900.0 <= state.total_equity <= 100_000.0

    # Mark-to-market on next day with REAL price drop must show negative unrealized PnL (no highest_price bug!)
    sig2 = TrackSignal.from_dict(sig.to_dict())
    sig2.signal_date = "2026-12-25"
    sig2.candidate_scores[0].raw_close = 3.600
    state2, _ = broker.apply_signal(sig2)
    assert state2.total_equity < state.total_equity

    nm = NotificationManager(archive_dir=tmp_path / "notes")
    title, body = nm.format_daily_brief([sig], {"demo": trades})
    res = nm.dispatch(title, body, dry_run=True)
    assert res[0]["ok"] is True


def test_pluggable_data_source_registry_includes_mcp():
    reg = build_default_registry()
    for name in ("tencent_em", "akshare", "baostock", "csv", "tushare", "http_api", "mcp"):
        assert name in reg.list_sources()
    mcp = MCPFinanceDataSource(transport="http", endpoint="http://localhost:9999/mcp")
    req = mcp._build_rpc_request({"code": "510300.SH"})
    assert req["jsonrpc"] == "2.0" and req["method"] == "tools/call"
    parsed = mcp._parse_mcp_result({"result": {"content": [{"type": "text", "text": '[{"date":"2026-01-02","close":4.0}]'}]}})
    assert parsed[0]["close"] == 4.0
