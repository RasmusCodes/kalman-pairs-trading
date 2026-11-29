"""Event types for the event-driven backtester.

Time is (day index, phase) with phase OPEN = 0 < CLOSE = 1. Every event carries the time it becomes known, so the
log shows exactly when a signal was formed, when the order was released and when it was filled.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class Phase(IntEnum):
    OPEN = 0
    CLOSE = 1


@dataclass(order=True)
class Stamp:
    day: int
    phase: Phase

    def label(self, dates) -> str:
        return f"{str(dates[self.day])[:10]} {'open' if self.phase == Phase.OPEN else 'close'}"


@dataclass
class MarketEvent:
    stamp: Stamp


@dataclass
class SignalEvent:
    stamp: Stamp
    pair_id: str
    action: str            # 'enter_long' | 'enter_short' | 'exit' | 'rebalance'
    z: float
    beta: float
    reason: str = ""


@dataclass
class OrderEvent:
    signal_stamp: Stamp
    exec_stamp: Stamp
    pair_id: str
    asset: int
    shares: float
    reason: str
    seq: int = 0


@dataclass
class FillEvent:
    stamp: Stamp
    pair_id: str
    asset: int
    shares: float
    price: float
    costs: dict = field(default_factory=dict)
    stale: bool = False
