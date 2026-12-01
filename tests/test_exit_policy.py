"""Profit lock and the paper comparison books."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from backend.core.config import EnvSettings, load_trading_config
from backend.core.models import MarketRegime, Side, TickSnapshot, utc_now_ms
from backend.engine.exit_policy import ProfitLock, evaluate
from backend.storage.database import Database


def ev(policy, peak, price, sl=95.0, side=Side.BUY, spread=0.0):
    return evaluate(policy, side=side, entry=100.0, risk=5.0, price=price, peak_r=peak, sl=sl, spread_px=spread)


def test_profit_lock_holds_below_trigger_then_breakeven_then_trails():
    pl = ProfitLock(be_at_r=0.5, be_offset_r=0.05, trail_start_r=1.0, trail_dist_r=0.5)
    assert ev(pl, 0.4, 102.0) == ("HOLD", 95.0)
    act, sl = ev(pl, 0.5, 102.5)
    assert act == "MOVE_SL" and abs(sl - 100.25) < 1e-9  # BE + 0.05R
    act, sl = ev(pl, 1.6, 108.0, sl=100.25)
    assert act == "MOVE_SL" and abs(sl - 105.5) < 1e-9  # peak 1.6R - 0.5R = 1.1R
    assert ev(pl, 1.6, 108.0, sl=106.0)[0] == "HOLD"  # never loosens


def test_profit_lock_sell_side_and_spread_cost():
    pl = ProfitLock()
    act, sl = ev(pl, 0.6, 97.0, sl=105.0, side=Side.SELL, spread=0.5)
    assert act == "MOVE_SL" and abs(sl - (100.0 - 0.25 - 0.5)) < 1e-9
