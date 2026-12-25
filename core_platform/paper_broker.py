"""Unified multi-account paper trading broker consuming standardized TrackSignal objects.

P0-2 upgraded features:
- Strict monotonic date guard (never replays historical dates)
- Blocks BUY on any candidate marked BLOCKED / UNTRADABLE
- FIFO lot-level tracking enforcing both T+1 and min_hold_days accurately on add-on buys
- Optional minimum commission per order (e.g. ¥5 for standard CN retail brokers)
- True two-stage `submit_signal()` (T close queue) -> `execute_pending()` (T+1 real open fill)
  alongside `apply_signal(..., immediate_sim=True)` for offline single-shot replay.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from core_platform.contracts import PaperAccountState, PaperPosition, PaperTrade, TrackSignal
from core_platform.paths import PAPER_ACCOUNTS_DIR


def _order_fee(gross: float, rate: float, min_commission: float = 0.0) -> float:
    if gross <= 0:
        return 0.0
    fee = gross * max(float(rate), 0.0)
    if min_commission > 0:
        fee = max(fee, float(min_commission))
    return fee


def _sync_position_from_lots(pos: PaperPosition, last_price: float) -> None:
    pos.lots = [lt for lt in pos.lots if int(lt["shares"]) > 0]
    total_sh = sum(int(lt["shares"]) for lt in pos.lots)
    pos.shares = total_sh
    pos.last_price = float(last_price)
    if total_sh > 0:
        tot_cost = sum(int(lt["shares"]) * float(lt["unit_cost"]) for lt in pos.lots)
        pos.avg_cost = tot_cost / total_sh
        pos.entry_date = min(str(lt["entry_date"]) for lt in pos.lots)
        pos.market_value = round(total_sh * pos.last_price, 2)
        pos.unrealized_pnl = round((pos.last_price - pos.avg_cost) * total_sh, 2)
        pos.unrealized_pnl_pct = round((pos.last_price / pos.avg_cost - 1.0) if pos.avg_cost > 0 else 0.0, 4)
    else:
        pos.market_value = 0.0
        pos.unrealized_pnl = 0.0
        pos.unrealized_pnl_pct = 0.0


class PaperBroker:
    """Maintains an isolated virtual cash/position ledger per specialist track."""

    def __init__(self, base_dir: str | Path | None = None, default_capital: float = 100_000.0) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else PAPER_ACCOUNTS_DIR
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.default_capital = default_capital

    def _state_path(self, track_id: str) -> Path:
        return self.base_dir / f"{track_id}.json"

    def _trades_path(self, track_id: str) -> Path:
        return self.base_dir / f"{track_id}_trades.csv"

    def _nav_path(self, track_id: str) -> Path:
        return self.base_dir / f"{track_id}_nav.csv"

    def load_or_create(self, track_id: str, track_name: str, initial_capital: float | None = None) -> PaperAccountState:
        path = self._state_path(track_id)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return PaperAccountState.from_dict(json.load(f))
        cap = initial_capital if initial_capital is not None else self.default_capital
        return PaperAccountState(
            track_id=track_id,
            track_name=track_name,
            initial_capital=cap,
            cash=cap,
            total_equity=cap,
            last_date="",
            peak_equity=cap,
        )

    def save_state(self, state: PaperAccountState) -> None:
        with open(self._state_path(state.track_id), "w", encoding="utf-8") as f:
            json.dump(state.to_dict(), f, ensure_ascii=False, indent=2)

    def _append_trades(self, track_id: str, trades: list[PaperTrade]) -> None:
        if not trades:
            return
        tpath = self._trades_path(track_id)
        new_df = pd.DataFrame([t.to_dict() for t in trades])
        if tpath.exists():
            old_df = pd.read_csv(tpath)
            df = pd.concat([old_df, new_df], ignore_index=True)
        else:
            df = new_df
        df.to_csv(tpath, index=False, encoding="utf-8-sig")

    def _append_nav(self, state: PaperAccountState) -> None:
        npath = self._nav_path(state.track_id)
        row = pd.DataFrame([{
            "date": state.last_date,
            "cash": round(state.cash, 2),
            "position_value": round(state.total_equity - state.cash, 2),
            "total_equity": round(state.total_equity, 2),
            "total_return": round(state.total_return, 6),
            "max_drawdown": round(state.max_drawdown, 6),
            "total_fees": round(state.total_fees, 2),
        }])
        if npath.exists():
            old = pd.read_csv(npath)
            old = old[old["date"] != state.last_date]
            df = pd.concat([old, row], ignore_index=True).sort_values("date")
        else:
            df = row
        df.to_csv(npath, index=False, encoding="utf-8-sig")

    def _execute_signal_at_prices(
        self,
        state: PaperAccountState,
        signal: TrackSignal,
        exec_date: str,
        price_map: dict[str, float],
        name_lookup: dict[str, str],
        prev_closes: dict[str, float] | None = None,
    ) -> list[PaperTrade]:
        rules = signal.market_rules
        lot = max(int(rules.lot_size), 1)
        min_comm = float(getattr(rules, "min_commission", 0.0) or 0.0)
        buy_fee_map = getattr(rules, "buy_fee_by_code", None) or {}
        sell_fee_map = getattr(rules, "sell_fee_by_code", None) or {}
        slip = float(rules.slippage_rate)

        def _buy_rate_for(code: str) -> float:
            return float(buy_fee_map.get(code, rules.buy_fee_rate)) + slip

        def _sell_rate_for(code: str) -> float:
            return float(sell_fee_map.get(code, rules.sell_fee_rate)) + slip

        risk_map = {c.code: c.risk_status for c in signal.candidate_scores}

        # 1) Mark-to-market existing positions strictly at real price
        mtm_equity = state.cash
        for code, pos in state.positions.items():
            px = price_map.get(code, pos.last_price)
            _sync_position_from_lots(pos, px)
            mtm_equity += pos.market_value

        def _is_limit_hit(code: str, px: float, side: str) -> bool:
            if not prev_closes or rules.limit_pct is None:
                return False
            pc = float(prev_closes.get(code, 0.0) or 0.0)
            if pc <= 0 or px <= 0:
                return False
            chg = px / pc - 1.0
            lim = float(rules.limit_pct) - 0.005
            return (chg >= lim) if side == "BUY" else (chg <= -lim)

        target_w = {k: float(v) for k, v in signal.target_weights.items() if v > 1e-4}
        desired_shares: dict[str, int] = {}
        for code, w in target_w.items():
            px = price_map.get(code, 0.0)
            if px <= 0:
                continue
            alloc = mtm_equity * w
            raw_shares = int(alloc / (px * (1.0 + _buy_rate_for(code))))
            desired_shares[code] = (raw_shares // lot) * lot

        trades: list[PaperTrade] = []

        # 2) Execute SELLS first (FIFO lot-level T+1 & min_hold_days checks!)
        exec_dt = pd.to_datetime(exec_date)
        for code in list(state.positions.keys()):
            pos = state.positions[code]
            px = price_map.get(code, pos.last_price)
            tgt_sh = desired_shares.get(code, 0)
            if tgt_sh >= pos.shares or px <= 0:
                continue
            if _is_limit_hit(code, px, "SELL"):
                continue

            need_sell = pos.shares - tgt_sh
            if tgt_sh > 0:
                need_sell = (need_sell // lot) * lot
            if need_sell <= 0:
                continue

            # FIFO consume only unlocked lots (T+1 AND min_hold_days)
            pos.lots.sort(key=lambda lt: str(lt["entry_date"]))
            unlocked_avail = 0
            for lt in pos.lots:
                lt_dt = pd.to_datetime(lt["entry_date"])
                held_days = (exec_dt - lt_dt).days
                if rules.t_plus >= 1 and str(lt["entry_date"]) == exec_date:
                    continue
                if rules.min_hold_days > 0 and held_days < int(rules.min_hold_days):
                    continue
                unlocked_avail += int(lt["shares"])

            sell_sh = min(need_sell, unlocked_avail)
            if tgt_sh > 0:
                sell_sh = (sell_sh // lot) * lot
            if sell_sh <= 0:
                continue

            rem = sell_sh
            cost_basis = 0.0
            for lt in pos.lots:
                if rem <= 0:
                    break
                lt_dt = pd.to_datetime(lt["entry_date"])
                held_days = (exec_dt - lt_dt).days
                if rules.t_plus >= 1 and str(lt["entry_date"]) == exec_date:
                    continue
                if rules.min_hold_days > 0 and held_days < int(rules.min_hold_days):
                    continue
                take = min(rem, int(lt["shares"]))
                lt["shares"] = int(lt["shares"]) - take
                cost_basis += take * float(lt["unit_cost"])
                rem -= take

            gross = sell_sh * px
            code_sell_rate = _sell_rate_for(code)
            fee = _order_fee(gross, code_sell_rate, min_comm)
            realized = gross - cost_basis - fee
            state.cash += gross - fee
            state.total_fees += fee
            _sync_position_from_lots(pos, px)
            trades.append(PaperTrade(
                trade_date=exec_date,
                signal_date=signal.signal_date,
                code=code,
                name=name_lookup.get(code, pos.name),
                side="SELL",
                shares=sell_sh,
                exec_price=round(px, 4),
                gross_amount=round(gross, 2),
                fee=round(fee, 2),
                reason="调仓卖出" if pos.shares == 0 else "减仓再平衡",
                realized_pnl=round(realized, 2),
            ))
            if pos.shares <= 0:
                del state.positions[code]

        # 3) Execute BUYS (block BLOCKED / UNTRADABLE & limit-up opens!)
        for code, tgt_sh in desired_shares.items():
            px = price_map.get(code, 0.0)
            if px <= 0:
                continue
            if risk_map.get(code, "PASS") in ("BLOCKED", "UNTRADABLE"):
                continue
            if _is_limit_hit(code, px, "BUY"):
                continue

            cur_sh = state.positions[code].shares if code in state.positions else 0
            if tgt_sh <= cur_sh:
                continue
            buy_sh = ((tgt_sh - cur_sh) // lot) * lot
            code_buy_rate = _buy_rate_for(code)
            max_cash_for_gross = max(0.0, state.cash - min_comm)
            max_afford = (int(max_cash_for_gross / (px * (1.0 + code_buy_rate))) // lot) * lot
            buy_sh = min(buy_sh, max_afford)
            while buy_sh > 0:
                gross = buy_sh * px
                fee = _order_fee(gross, code_buy_rate, min_comm)
                if gross + fee <= state.cash + 1e-6:
                    break
                buy_sh -= lot
            if buy_sh <= 0:
                continue

            gross = buy_sh * px
            fee = _order_fee(gross, code_buy_rate, min_comm)
            state.cash -= gross + fee
            state.total_fees += fee
            unit_cost = (gross + fee) / buy_sh
            new_lot = {"entry_date": exec_date, "shares": int(buy_sh), "unit_cost": unit_cost}

            if code in state.positions:
                pos = state.positions[code]
                pos.lots.append(new_lot)
                _sync_position_from_lots(pos, px)
            else:
                pos = PaperPosition(
                    code=code,
                    name=name_lookup.get(code, code),
                    shares=int(buy_sh),
                    avg_cost=unit_cost,
                    last_price=px,
                    entry_date=exec_date,
                    lots=[new_lot],
                )
                _sync_position_from_lots(pos, px)
                state.positions[code] = pos

            trades.append(PaperTrade(
                trade_date=exec_date,
                signal_date=signal.signal_date,
                code=code,
                name=name_lookup.get(code, code),
                side="BUY",
                shares=buy_sh,
                exec_price=round(px, 4),
                gross_amount=round(gross, 2),
                fee=round(fee, 2),
                reason="新入选买入" if cur_sh == 0 else "加仓再平衡",
            ))

        # 4) Final real-price MTM & stats
        final_eq = state.cash
        for pos in state.positions.values():
            px = price_map.get(pos.code, pos.last_price)
            _sync_position_from_lots(pos, px)
            final_eq += pos.market_value

        state.last_date = exec_date
        state.total_equity = round(final_eq, 2)
        state.total_return = round(state.total_equity / state.initial_capital - 1.0, 6)
        state.peak_equity = max(state.peak_equity, state.total_equity)
        dd = 1.0 - state.total_equity / state.peak_equity if state.peak_equity > 0 else 0.0
        state.max_drawdown = round(max(state.max_drawdown, dd), 6)
        return trades

    def submit_signal(self, signal: TrackSignal) -> tuple[PaperAccountState, list[PaperTrade]]:
        """Realistic two-stage submission: `next_open` queues pending_signal for T+1 open;
        `same_day_close` executes immediately at T close NAV.
        """
        if "same_day_close" in str(signal.execute_timing):
            return self.apply_signal(signal, immediate_sim=True)

        init_cap = signal.metadata.get("initial_capital") if isinstance(signal.metadata, dict) else None
        state = self.load_or_create(signal.track_id, signal.track_name, initial_capital=float(init_cap) if init_cap else None)
        state.pending_signal = signal.to_dict()
        # Update MTM to signal close without filling
        price_map = {c.code: float(c.raw_close) for c in signal.candidate_scores if c.raw_close > 0}
        eq = state.cash
        for pos in state.positions.values():
            _sync_position_from_lots(pos, price_map.get(pos.code, pos.last_price))
            eq += pos.market_value
        state.total_equity = round(eq, 2)
        state.total_return = round(state.total_equity / state.initial_capital - 1.0, 6)
        self.save_state(state)
        return state, []

    def execute_pending(
        self,
        track_id: str,
        exec_date: str,
        open_prices: dict[str, float],
        prev_closes: dict[str, float] | None = None,
    ) -> tuple[PaperAccountState, list[PaperTrade]]:
        """Fill queued pending_signal on T+1 real open prices (strictly after signal_date!)."""
        path = self._state_path(track_id)
        if not path.exists():
            raise FileNotFoundError(f"Paper account not found: {track_id}")
        state = self.load_or_create(track_id, track_id)
        if not state.pending_signal:
            return state, []
        sig = TrackSignal.from_dict(state.pending_signal)
        if exec_date <= sig.signal_date:
            raise ValueError(f"Cannot execute pending signal from {sig.signal_date} on earlier/same date {exec_date}!")
        name_lookup = {c.code: c.name for c in sig.candidate_scores}
        price_map = {k: float(v) for k, v in open_prices.items() if v and v > 0}
        trades = self._execute_signal_at_prices(state, sig, exec_date, price_map, name_lookup, prev_closes=prev_closes)
        state.pending_signal = None
        self.save_state(state)
        self._append_trades(track_id, trades)
        self._append_nav(state)
        return state, trades

    def apply_signal(
        self,
        signal: TrackSignal,
        exec_prices: dict[str, float] | None = None,
        names_map: dict[str, str] | None = None,
        immediate_sim: bool = True,
    ) -> tuple[PaperAccountState, list[PaperTrade]]:
        """Execute target_weights against real prices (or queue for T+1 open when immediate_sim=False)."""
        if not immediate_sim:
            return self.submit_signal(signal)

        init_cap = signal.metadata.get("initial_capital") if isinstance(signal.metadata, dict) else None
        state = self.load_or_create(
            signal.track_id,
            signal.track_name,
            initial_capital=float(init_cap) if init_cap else None,
        )
        price_map: dict[str, float] = {}
        name_lookup: dict[str, str] = dict(names_map or {})
        for c in signal.candidate_scores:
            if c.raw_close > 0:
                price_map[c.code] = float(c.raw_close)
            name_lookup.setdefault(c.code, c.name)
        if exec_prices:
            price_map.update({k: float(v) for k, v in exec_prices.items() if v and v > 0})

        # Strict monotonic date guard: ignore replays of older/equal dates (MTM only!)
        if state.last_date and signal.signal_date <= state.last_date:
            mtm_eq = state.cash
            for code, pos in state.positions.items():
                _sync_position_from_lots(pos, price_map.get(code, pos.last_price))
                mtm_eq += pos.market_value
            state.total_equity = round(mtm_eq, 2)
            state.total_return = round(state.total_equity / state.initial_capital - 1.0, 6)
            self.save_state(state)
            return state, []

        trades = self._execute_signal_at_prices(state, signal, signal.signal_date, price_map, name_lookup)
        state.pending_signal = signal.to_dict()
        self.save_state(state)
        self._append_trades(signal.track_id, trades)
        self._append_nav(state)
        return state, trades

    def list_accounts(self) -> list[PaperAccountState]:
        accounts: list[PaperAccountState] = []
        for p in sorted(self.base_dir.glob("*.json")):
            with open(p, "r", encoding="utf-8") as f:
                accounts.append(PaperAccountState.from_dict(json.load(f)))
        return accounts

    def load_trades_df(self, track_id: str) -> pd.DataFrame:
        p = self._trades_path(track_id)
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    def load_nav_df(self, track_id: str) -> pd.DataFrame:
        p = self._nav_path(track_id)
        return pd.read_csv(p) if p.exists() else pd.DataFrame()
