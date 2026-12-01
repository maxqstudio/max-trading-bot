"""Offline Raw outcomes through the existing engine; never connects to a broker."""
from __future__ import annotations

import asyncio
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from backend.core.config import EnvSettings, config_fingerprint
from backend.core.models import TickSnapshot, TradingMode

REPLAY_VERSION = 1


def history_readiness(bars, as_of, offset):
    cutoff = as_of-28*86400
    closed = [b for b in bars if b.timestamp-offset+60<=as_of]
    # The preceding week allows the rolling boundary to fall inside a market closure.
    warm = [b for b in closed if b.timestamp-offset<cutoff]
    recent = closed[-1].timestamp-offset+60 if closed else 0
    weekend = datetime.fromtimestamp(as_of, timezone.utc).weekday() in (5,6)
    fresh = as_of-recent <= (3*86400 if weekend else 600)
    gaps = [b.timestamp-a.timestamp for a,b in zip(closed,closed[1:])]
    ready = len(warm)>=600 and fresh and not any(g>3*86400 for g in gaps)
    return dict(ready=ready, bars=len(closed), warmup_bars=len(warm), latest_close=recent,
        reason="History ready for deterministic replay" if ready else
        "Waiting for recent Gold M1 history covering 28 days plus at least 600 warmup bars",
        max_gap_seconds=max(gaps,default=0))


class ReplayStore:
    def __init__(self):
        self.trades = []

    async def save_trade(self, trade):
        self.trades.append(trade.model_copy(update={"execution_origin":"BACKTEST"}))
        return True

    async def save_decision(self, event):
        pass

    async def set_kv(self, *args, **kwargs):
        pass


def replay_key(bars, config, spec, offset, cutoff, as_of, costs, news):
    body = dict(version=REPLAY_VERSION, config=config_fingerprint(config),
        capital=config.paper.start_equity, spec=spec.model_dump(mode="json"), offset=offset,
        cutoff=cutoff, as_of=as_of, costs=costs, news=news,
        bars=[b.model_dump(mode="json") for b in bars])
    root = Path(__file__).resolve().parents[1]
    body["engine_sha256"] = hashlib.sha256(b"".join(
        p.read_bytes() for folder in ("strategies","features","risk","engine")
        for p in sorted((root/folder).glob("*.py")))).hexdigest()
    return hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()


async def replay_raw(bars, config, spec, offset, cutoff, as_of, costs, *, news=(), progress=None, cancel=None):
    from backend.engine.orchestrator import TradingOrchestrator
    store = ReplayStore()
    cfg = config.model_copy(deep=True)
    cfg.app.trading_mode = TradingMode.SHADOW_ONLY
    # Use a separate kill-store and no initialized runtime/model state.
    with tempfile.TemporaryDirectory(prefix="maxbot-replay-") as folder:
        cfg.app.kill_switch_path = str(Path(folder)/"kill.json")
        engine = TradingOrchestrator(cfg,EnvSettings(_env_file=None,allow_live_trading=False),store)
        engine.specs = {"XAUUSD":spec.model_copy(deep=True)}
        engine.server_offset_sec = offset
        engine.shields._news_events = list(news)
        if costs:
            engine.paper_costs = lambda _symbol: costs
        ordered = sorted({b.timestamp:b for b in bars if b.symbol=="XAUUSD" and b.timeframe=="M1"
                          and b.timestamp-offset+60<=as_of}.values(),key=lambda b:b.timestamp)
        for index, bar in enumerate(ordered):
            if cancel and cancel.is_set():
                raise asyncio.CancelledError()
            utc_open = bar.timestamp-offset
            if utc_open<cutoff:
                engine.bars["XAUUSD"].append(bar)
                continue
            spread = bar.spread_points*spec.point
            # M1 has no tick ordering. Visit the adverse extreme before the favourable
            # extreme for an existing position; entries are evaluated only after close.
            position = engine.paper_positions.get("XAUUSD")
            extremes = (bar.high,bar.low) if position and position.side=="SELL" else (bar.low,bar.high)
            for second, price in zip((0,20,40,59),(bar.open,*extremes,bar.close)):
                tick = TickSnapshot(symbol="XAUUSD",bid=price,ask=price+spread,
                    spread_points=bar.spread_points,timestamp_ms=(utc_open+second)*1000)
                engine.ticks["XAUUSD"] = tick
                await engine._update_paper_position(tick,utc_open+second)
            engine.shields.record_spread("XAUUSD",bar.spread_points)
            engine.bars["XAUUSD"].append(bar)
            engine._clock_ms = lambda: (utc_open+60)*1000
            await engine._evaluate_symbol_on_bar_close(bar,utc_open+60)
            if progress and (index%250==0 or index==len(ordered)-1):
                progress(dict(processed=index+1,total=len(ordered),closed_trades=len(store.trades)))
        trades = [t for t in store.trades if cutoff<=t.open_time<=t.close_time<=as_of]
        return dict(source="DETERMINISTIC_RAW_REPLAY",samples=[dict(features=t.entry_features,
            start=t.open_time,end=t.close_time,pnl_r=t.pnl_r) for t in trades],
            trades=len(trades), bars=len(ordered), cutoff=cutoff, through=as_of,
            config_fingerprint=config_fingerprint(config),
            capital=config.paper.start_equity,
            open_positions_excluded=len(engine.paper_positions),
            assumptions="M1 OHLC, adverse extreme first, stored spread, configured costs; not broker ticks. "
                "Current broker UTC offset applied across the window; historical DST and news completeness unverified.")


def run_replay(*args, **kwargs):
    return asyncio.run(replay_raw(*args, **kwargs))
