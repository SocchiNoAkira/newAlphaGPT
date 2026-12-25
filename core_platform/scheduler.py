"""Unified scheduler & daily workflow runner consuming any registered track's TrackSignal."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core_platform.contracts import PaperTrade, TrackSignal
from core_platform.notifier import NotificationManager
from core_platform.paper_broker import PaperBroker
from core_platform.paths import SIGNALS_DIR
from core_platform.registry import TrackEntry, discover_tracks


def run_daily_cycle(
    track_ids: list[str] | None = None,
    offline_only: bool = True,
    send_notifications: bool = False,
) -> dict[str, Any]:
    tracks = discover_tracks()
    targets = track_ids or list(tracks.keys())
    broker = PaperBroker()
    notifier = NotificationManager()

    signals: list[TrackSignal] = []
    trades_by_track: dict[str, list[PaperTrade]] = {}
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

        state, trades = broker.apply_signal(sig)
        trades_by_track[tid] = trades
        print(f"[PaperBroker] {tid} | date={sig.signal_date} | equity={state.total_equity:,.2f} | trades={len(trades)}")

    title, body = notifier.format_daily_brief(signals, trades_by_track=trades_by_track)
    notify_results = notifier.dispatch(title, body, dry_run=not send_notifications)
    return {
        "signals": [s.to_dict() for s in signals],
        "notify_title": title,
        "notify_results": notify_results,
    }
