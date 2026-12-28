"""Unified scheduler & daily workflow runner consuming any registered track's TrackSignal.

V2 P0 alignment:
- Strictly respects winning_rebalance_freq, winning_min_hold_days, rebal_needed, and drift buffer
- Optional two-stage submit_signal() -> execute_pending() realistic T+1 open workflow
"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd

from core_platform.contracts import PaperAccountState, PaperTrade, TrackSignal
from core_platform.notifier import NotificationManager
from core_platform.paper_broker import PaperBroker, _sync_position_from_lots
from core_platform.paths import SIGNALS_DIR
from core_platform.registry import TrackEntry, discover_tracks


def _mark_to_market_only(broker: PaperBroker, state: PaperAccountState, signal: TrackSignal) -> PaperAccountState:
    price_map = {c.code: float(c.raw_close) for c in signal.candidate_scores if c.raw_close > 0}
    eq = state.cash
    for code, pos in state.positions.items():
        _sync_position_from_lots(pos, price_map.get(code, pos.last_price))
        eq += pos.market_value
    state.total_equity = round(eq, 2)
    state.total_return = round(state.total_equity / state.initial_capital - 1.0, 6)
    broker.save_state(state)
    return state


def should_rebalance_signal(
    sig: TrackSignal,
    state: PaperAccountState,
    last_trade_date: str | None = None,
    drift_threshold: float = 0.05,
) -> tuple[bool, str]:
    """Check whether PaperBroker should execute a new rebalance for `sig`."""
    if not state.positions:
        return True, "首次建仓"
    if str(sig.regime_status).upper() == "DEFENSIVE":
        return True, "防御风控触发，立即调仓"

    meta = sig.metadata if isinstance(sig.metadata, dict) else {}
    if meta.get("rebal_needed") is False:
        return False, "信号标记无需调仓"

    eq = max(float(state.total_equity), 1e-6)
    all_codes = set(state.positions.keys()) | set(sig.target_weights.keys())
    max_drift = max(
        abs(
            (state.positions[c].market_value / eq if c in state.positions else 0.0)
            - float(sig.target_weights.get(c, 0.0))
        )
        for c in all_codes
    )
    if max_drift < float(drift_threshold):
        return False, f"最大权重偏离 {max_drift:.1%} < {drift_threshold:.0%} 缓冲带"

    ref_date = last_trade_date or state.last_date
    if ref_date:
        try:
            sig_dt = pd.Timestamp(sig.signal_date)
            ref_dt = pd.Timestamp(ref_date)
            cal_days = int((sig_dt - ref_dt).days)
            min_hold = int(meta.get("winning_min_hold_days") or sig.market_rules.min_hold_days or 0)
            if min_hold > 0 and cal_days < min_hold:
                return False, f"未满最短持有期 ({cal_days}d < {min_hold}d)"
            freq = str(meta.get("winning_freq") or meta.get("winning_rebalance_freq") or "").lower()
            if freq in ("weekly", "staggered_biweekly"):
                sig_iso = sig_dt.isocalendar()
                ref_iso = ref_dt.isocalendar()
                if (int(sig_iso[0]), int(sig_iso[1])) == (int(ref_iso[0]), int(ref_iso[1])) and cal_days < 5:
                    return False, f"本交易周已调仓 ({freq})"
            elif freq == "biweekly" and cal_days < 12:
                return False, f"未满双周调仓间隔 ({cal_days}d < 12d)"
            elif freq == "monthly" and sig.signal_date[:7] == ref_date[:7]:
                return False, "本月已调仓 (monthly)"
        except Exception:
            pass

    return True, "满足周期与偏离阈值，执行调仓"


def run_daily_cycle(
    track_ids: list[str] | None = None,
    offline_only: bool = True,
    send_notifications: bool = False,
    two_stage: bool = False,
    enforce_schedule: bool = True,
    drift_threshold: float = 0.05,
) -> dict[str, Any]:
    tracks = discover_tracks()
    targets = track_ids or list(tracks.keys())
    broker = PaperBroker()
    notifier = NotificationManager()

    signals: list[TrackSignal] = []
    trades_by_track: dict[str, list[PaperTrade]] = {}
    schedule_decisions: dict[str, dict[str, Any]] = {}
    signals_dir = SIGNALS_DIR
    signals_dir.mkdir(parents=True, exist_ok=True)

    for tid in targets:
        if tid not in tracks:
            raise ValueError(f"Unknown track '{tid}'. Available: {list(tracks.keys())}")
        entry: TrackEntry = tracks[tid]
        sig_mod = entry.module("signal_generator")
        sig: TrackSignal = sig_mod.generate_signal(offline_only=offline_only)
        signals.append(sig)

        with open(signals_dir / f"{tid}_latest.json", "w", encoding="utf-8") as f:
            json.dump(sig.to_dict(), f, ensure_ascii=False, indent=2)

        state = broker.load_or_create(tid, sig.track_name)
        trades: list[PaperTrade] = []

        # If two-stage mode and there is a queued signal strictly earlier than today, fill it first.
        if two_stage and state.pending_signal:
            p_date = str(state.pending_signal.get("signal_date", ""))
            if p_date and sig.signal_date > p_date:
                open_px = {c.code: float(c.raw_close) for c in sig.candidate_scores if c.raw_close > 0}
                state, filled = broker.execute_pending(tid, sig.signal_date, open_px)
                trades.extend(filled)

        last_tr_date = None
        tr_df = broker.load_trades_df(tid)
        if not tr_df.empty and "trade_date" in tr_df.columns:
            last_tr_date = str(tr_df["trade_date"].max())

        do_rebal, reason = (
            should_rebalance_signal(sig, state, last_trade_date=last_tr_date, drift_threshold=drift_threshold)
            if enforce_schedule
            else (True, "强制执行")
        )
        schedule_decisions[tid] = {"rebalanced": bool(do_rebal), "reason": reason}

        if not do_rebal:
            state = _mark_to_market_only(broker, state, sig)
            print(f"[PaperBroker] {tid} | date={sig.signal_date} | SKIP ({reason}) | equity={state.total_equity:,.2f}")
        elif two_stage:
            state, new_tr = broker.submit_signal(sig)
            trades.extend(new_tr)
            print(f"[PaperBroker] {tid} | date={sig.signal_date} | QUEUED ({reason}) | equity={state.total_equity:,.2f} | filled={len(trades)}")
        else:
            state, new_tr = broker.apply_signal(sig)
            trades.extend(new_tr)
            print(f"[PaperBroker] {tid} | date={sig.signal_date} | equity={state.total_equity:,.2f} | trades={len(trades)} ({reason})")

        trades_by_track[tid] = trades

    title, body = notifier.format_daily_brief(signals, trades_by_track=trades_by_track)
    notify_results = notifier.dispatch(title, body, dry_run=not send_notifications)
    return {
        "signals": [s.to_dict() for s in signals],
        "schedule_decisions": schedule_decisions,
        "notify_title": title,
        "notify_results": notify_results,
    }