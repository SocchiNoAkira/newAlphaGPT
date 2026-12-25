"""Standardized cross-layer contracts decoupling specialist tracks from platform services."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class MarketRules:
    t_plus: int = 1
    lot_size: int = 100
    buy_fee_rate: float = 0.0003
    sell_fee_rate: float = 0.0003
    slippage_rate: float = 0.0001
    min_hold_days: int = 0
    min_commission: float = 0.0
    allow_short: bool = False
    limit_pct: float | None = 0.10
    buy_fee_by_code: dict[str, float] = field(default_factory=dict)
    sell_fee_by_code: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MarketRules:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class CandidateScore:
    code: str
    name: str
    category: str
    score: float
    rank: int
    raw_close: float
    premium_rate: float | None = None
    risk_status: str = "PASS"  # PASS | BLOCKED | UNTRADABLE
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FormulaSummary:
    tokens: list[int]
    rpn_expr: str
    readable_expr: str
    chinese_explanation: str
    weight: float = 1.0
    train_score: float = 0.0
    val_score: float = 0.0
    test_score: float = 0.0
    val_metrics: dict[str, Any] = field(default_factory=dict)
    test_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrackSignal:
    track_id: str
    track_name: str
    signal_date: str
    execute_timing: str
    market_rules: MarketRules
    target_weights: dict[str, float]
    candidate_scores: list[CandidateScore]
    ensemble_formulas: list[str]
    ensemble_explanations: list[str]
    summary_text: str
    regime_status: str = "NORMAL"
    snapshot_id: str = ""
    snapshot_sha256: str = ""
    generated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "track_name": self.track_name,
            "signal_date": self.signal_date,
            "execute_timing": self.execute_timing,
            "market_rules": self.market_rules.to_dict(),
            "target_weights": dict(self.target_weights),
            "candidate_scores": [c.to_dict() for c in self.candidate_scores],
            "ensemble_formulas": list(self.ensemble_formulas),
            "ensemble_explanations": list(self.ensemble_explanations),
            "summary_text": self.summary_text,
            "regime_status": self.regime_status,
            "snapshot_id": self.snapshot_id,
            "snapshot_sha256": self.snapshot_sha256,
            "generated_at": self.generated_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackSignal:
        return cls(
            track_id=data["track_id"],
            track_name=data["track_name"],
            signal_date=data["signal_date"],
            execute_timing=data.get("execute_timing", "next_open"),
            market_rules=MarketRules.from_dict(data.get("market_rules", {})),
            target_weights=dict(data.get("target_weights", {})),
            candidate_scores=[CandidateScore(**c) for c in data.get("candidate_scores", [])],
            ensemble_formulas=list(data.get("ensemble_formulas", [])),
            ensemble_explanations=list(data.get("ensemble_explanations", [])),
            summary_text=data.get("summary_text", ""),
            regime_status=data.get("regime_status", "NORMAL"),
            snapshot_id=data.get("snapshot_id", ""),
            snapshot_sha256=data.get("snapshot_sha256", ""),
            generated_at=data.get("generated_at", ""),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class PaperPosition:
    code: str
    name: str
    shares: int
    avg_cost: float
    last_price: float
    entry_date: str
    market_value: float = 0.0
    unrealized_pnl: float = 0.0
    unrealized_pnl_pct: float = 0.0
    lots: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PaperPosition:
        obj = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        if not obj.lots and obj.shares > 0:
            obj.lots = [{"entry_date": obj.entry_date, "shares": int(obj.shares), "unit_cost": float(obj.avg_cost)}]
        return obj


@dataclass
class PaperTrade:
    trade_date: str
    signal_date: str
    code: str
    name: str
    side: str  # BUY | SELL
    shares: int
    exec_price: float
    gross_amount: float
    fee: float
    reason: str
    realized_pnl: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PaperAccountState:
    track_id: str
    track_name: str
    initial_capital: float
    cash: float
    total_equity: float
    last_date: str
    positions: dict[str, PaperPosition] = field(default_factory=dict)
    total_fees: float = 0.0
    total_return: float = 0.0
    peak_equity: float = 0.0
    max_drawdown: float = 0.0
    pending_signal: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "track_name": self.track_name,
            "initial_capital": self.initial_capital,
            "cash": self.cash,
            "total_equity": self.total_equity,
            "last_date": self.last_date,
            "positions": {k: v.to_dict() for k, v in self.positions.items()},
            "total_fees": self.total_fees,
            "total_return": self.total_return,
            "peak_equity": self.peak_equity,
            "max_drawdown": self.max_drawdown,
            "pending_signal": self.pending_signal,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PaperAccountState:
        positions = {k: PaperPosition.from_dict(v) for k, v in data.get("positions", {}).items()}
        return cls(
            track_id=data["track_id"],
            track_name=data.get("track_name", data["track_id"]),
            initial_capital=float(data["initial_capital"]),
            cash=float(data["cash"]),
            total_equity=float(data["total_equity"]),
            last_date=data.get("last_date", ""),
            positions=positions,
            total_fees=float(data.get("total_fees", 0.0)),
            total_return=float(data.get("total_return", 0.0)),
            peak_equity=float(data.get("peak_equity", data["initial_capital"])),
            max_drawdown=float(data.get("max_drawdown", 0.0)),
            pending_signal=data.get("pending_signal"),
        )


@dataclass
class BacktestMetrics:
    label: str
    start_date: str
    end_date: str
    days: int
    total_return: float
    ann_return: float
    ann_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    daily_win_rate: float
    ann_turnover: float
    dominance_ratio: float = 0.0
    total_trades: int = 0
    yearly_returns: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
