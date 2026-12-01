"""M15/H1 direction, sessions, entry filters (off / on / auto), MT5 calendar and the ML features."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backend.core.config import EnvSettings, load_trading_config
from backend.core.models import AccountState, Bar, BridgeSyncRequest, CalendarEvent, MarketRegime, Side, TickSnapshot, utc_now_ms
from backend.engine.filters import FilterLearner, decide, htf_bucket
from backend.engine.orchestrator import TradingOrchestrator
from backend.features.htf import alignment, htf_bias, htf_bias_series, session_of
from backend.storage.database import Database

T0 = 1_795_000_000 - (1_795_000_000 % 3600)  # an hour boundary


def trend_bars(n: int, step: float, wiggle: float = 0.3) -> list[Bar]:
    out, px = [], 2000.0
    for i in range(n):
        o = px
        px = px + step + (wiggle if i % 2 else -wiggle) * 0.5
        out.append(Bar(symbol="XAUUSD", timestamp=T0 + i * 60, open=o, high=max(o, px) + wiggle, low=min(o, px) - wiggle, close=px))
    return out


def test_htf_bias_up_down_and_not_enough_data():
    up = trend_bars(30 * 60, 0.05)
    down = trend_bars(30 * 60, -0.05)
    assert htf_bias(up, 60) == 1 and htf_bias(up, 15) == 1
    assert htf_bias(down, 60) == -1
    assert htf_bias(up[:600], 60) == 0  # only 10 H1 candles: no opinion yet
    flat = trend_bars(30 * 60, 0.0)
    assert htf_bias(flat, 60) == 0


def test_htf_series_is_causal():
    bars = trend_bars(30 * 60, 0.05)
    series = htf_bias_series(bars, 60)
    assert len(series) == len(bars)
    # Value at bar i only depends on bars up to i
    for i in (900, 1300, 1799):
        assert series[i] == htf_bias(bars[: i + 1], 60)


def test_sessions_and_alignment():
    day = T0 - (T0 % 86400)
    assert session_of(day + 3 * 3600) == "asia"
    assert session_of(day + 8 * 3600) == "london"
    assert session_of(day + 13 * 3600) == "overlap"
    assert session_of(day + 17 * 3600) == "newyork"
    assert session_of(day + 22 * 3600) == "late"
    # Bar times are broker server time: GMT+2 server, 10:00 on the server is 08:00 UTC
    assert session_of(day + 10 * 3600, server_offset_sec=7200) == "london"
    assert alignment(1.0, 1) == 1 and alignment(-1.0, 1) == -1 and alignment(-1.0, 0) == 0
    assert htf_bucket(1, -1, "M15") == "with" and htf_bucket(1, -1, "H1") == "against"
    assert htf_bucket(1, -1, "BOTH") == "against" and htf_bucket(1, 0, "BOTH") == "with"


def test_auto_mode_blocks_only_with_evidence():
    fl = FilterLearner(min_samples=10)
    args = dict(htf_timeframe="H1", session_mode="off", blocked_sessions=[], m15=0, h1=-1, session="london")
    assert decide(fl, htf_mode="auto", **args).code == ""
    assert decide(fl, htf_mode="on", **args).code == "HTF_AGAINST"
    assert decide(fl, htf_mode="off", **args).code == ""
    for i in range(12):
        fl.record(0, -1, "london", -0.9 if i % 4 else 0.5)  # against the H1 direction: mostly losers
        fl.record(0, 1, "london", 0.6 if i % 3 else -1.0)  # with it: mostly winners
    assert fl.clearly_worse("htf:H1", "against")
    assert decide(fl, htf_mode="auto", **args).code == "HTF_AGAINST"
    # Session auto: london is the only session, so it cannot be "worse than the rest"
    assert decide(fl, htf_mode="off", htf_timeframe="H1", session_mode="auto", blocked_sessions=[], m15=0, h1=0, session="london").code == ""
    assert decide(fl, htf_mode="off", htf_timeframe="H1", session_mode="on", blocked_sessions=["asia"], m15=0, h1=0, session="asia").code == "SESSION_FILTER"
    fl2 = FilterLearner(min_samples=10)
    fl2.load(fl.to_dict())
    assert fl2.clearly_worse("htf:H1", "against")
