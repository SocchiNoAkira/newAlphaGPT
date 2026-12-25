"""Optional live broker interface (Stage 4 placeholder — strictly disabled by default)."""
from abc import ABC, abstractmethod
import os
from core_platform.contracts import TrackSignal


class BaseLiveBroker(ABC):
    @abstractmethod
    def submit_signal(self, signal: TrackSignal) -> dict:
        pass


class MiniQMTStubBroker(BaseLiveBroker):
    """Safety-locked stub for future MiniQMT (xtquant) integration."""

    def submit_signal(self, signal: TrackSignal) -> dict:
        if os.getenv("LIVE_TRADING_ENABLED", "false").lower() != "true":
            raise PermissionError(
                "Live trading is safety-locked (LIVE_TRADING_ENABLED != 'true'). "
                "Complete paper-trading verification before enabling any live broker."
            )
        raise NotImplementedError("Connect xtquant XtQuantTrader here when account & quota are ready.")
