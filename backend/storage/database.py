from __future__ import annotations

import asyncio
import json
from pathlib import Path
import aiosqlite
from backend.core.models import Bar, DecisionEvent, TradeRecord


class Database:
    def __init__(self, db_path="data/bot/trading.db"):
        self.db_path = Path(db_path)
        self._conn = None
        self._write_lock = asyncio.Lock()

    @property
    def conn(self):
        if self._conn is None:
            raise RuntimeError("Database not connected")
        return self._conn

    async def connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self.conn.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA busy_timeout=5000;
            CREATE TABLE IF NOT EXISTS bars (
                symbol TEXT, timeframe TEXT, timestamp INTEGER, payload TEXT NOT NULL,
                PRIMARY KEY(symbol,timeframe,timestamp));
            CREATE TABLE IF NOT EXISTS trades (
                trade_id TEXT PRIMARY KEY, close_time INTEGER, payload TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS idx_trade_close_time ON trades(close_time DESC);
            CREATE TABLE IF NOT EXISTS decisions (
                id TEXT PRIMARY KEY, timestamp_ms INTEGER, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS kv_state (key TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS equity_curve (timestamp_ms INTEGER PRIMARY KEY, payload TEXT NOT NULL);
        """)
        await self.conn.commit()

    async def close(self):
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def save_bars(self, bars):
        async with self._write_lock:
            await self.conn.executemany("INSERT OR REPLACE INTO bars VALUES (?,?,?,?)",
                [(b.symbol,b.timeframe,b.timestamp,b.model_dump_json()) for b in bars])
            await self.conn.commit()

    async def load_recent_bars(self, symbol, timeframe="M1", limit=3000):
        rows = await (await self.conn.execute(
            "SELECT payload FROM bars WHERE symbol=? AND timeframe=? ORDER BY timestamp DESC LIMIT ?",
            (symbol,timeframe,limit))).fetchall()
        return [Bar.model_validate_json(r["payload"]) for r in reversed(rows)]

    async def load_bar_window(self, symbol, start, stop):
        rows = await (await self.conn.execute(
            "SELECT payload FROM bars WHERE symbol=? AND timeframe='M1' AND timestamp>=? AND timestamp<? ORDER BY timestamp",
            (symbol,start,stop))).fetchall()
        return [Bar.model_validate_json(r["payload"]) for r in rows]

    async def get_bar_coverage(self, timeframe="M1", since=None, until=None):
        where = "timeframe=?" + (" AND timestamp>=?" if since is not None else "")
        params = [timeframe] + ([since] if since is not None else [])
        if until is not None:
            where += " AND timestamp<?"
            params.append(until)
        rows = await (await self.conn.execute(
            "SELECT symbol,COUNT(*) bars,MIN(timestamp) first_timestamp,MAX(timestamp) last_timestamp "
            f"FROM bars WHERE {where} GROUP BY symbol",params)).fetchall()
        return [dict(r) for r in rows]

    async def save_trade(self, trade):
        payload = trade.model_dump(mode="json")
        payload["entry_features"] = trade.entry_features
        async with self._write_lock:
            cursor = await self.conn.execute("INSERT OR IGNORE INTO trades VALUES (?,?,?)",
                (trade.trade_id,trade.close_time,json.dumps(payload)))
            await self.conn.commit()
            return cursor.rowcount > 0

    async def list_trades(self,limit=100,symbol=None,is_shadow=None,version_id=None,execution_origins=None,
                          paper_book=None,opened_after=None,closed_after=None,paper_run_id=None,config_fingerprint=None):
        where,params = [],[]
        for name,value in (("symbol",symbol if symbol!="ALL" else None),("is_shadow",is_shadow),
            ("version_id",version_id),("paper_book",paper_book),("paper_run_id",paper_run_id),
            ("config_fingerprint",config_fingerprint)):
            if value is not None:
                where.append(f"json_extract(payload,'$.{name}') = ?")
                params.append(value)
        if execution_origins is not None:
            if not execution_origins:
                return []
            where.append("json_extract(payload,'$.execution_origin') IN ("+",".join("?" for _ in execution_origins)+")")
            params.extend(execution_origins)
        if opened_after is not None:
            where.append("json_extract(payload,'$.open_time') >= ?")
            params.append(opened_after)
        if closed_after is not None:
            where.append("close_time >= ?")
            params.append(closed_after)
        sql = "SELECT payload FROM trades"+(" WHERE "+" AND ".join(where) if where else "")
        sql += " ORDER BY close_time DESC LIMIT ?"
        params.append(min(max(int(limit),1),1000000))
        rows = await (await self.conn.execute(sql,params)).fetchall()
        return [TradeRecord.model_validate_json(row["payload"]) for row in rows]

    async def save_decision(self, event):
        async with self._write_lock:
            await self.conn.execute("INSERT OR REPLACE INTO decisions VALUES (?,?,?)",
                (event.id,event.timestamp_ms,event.model_dump_json()))
            await self.conn.commit()

    async def list_decisions(self, limit=80, category=None):
        rows = await (await self.conn.execute(
            "SELECT payload FROM decisions ORDER BY timestamp_ms DESC LIMIT ?",(limit,))).fetchall()
        events = [DecisionEvent.model_validate_json(r["payload"]) for r in rows]
        return [e for e in events if category is None or e.category==category]

    async def set_kv(self, key, value, updated_at_ms=0):
        async with self._write_lock:
            await self.conn.execute("INSERT OR REPLACE INTO kv_state VALUES (?,?)",(key,json.dumps(value)))
            await self.conn.commit()

    async def get_kv(self, key):
        row = await (await self.conn.execute("SELECT payload FROM kv_state WHERE key=?",(key,))).fetchone()
        return json.loads(row["payload"]) if row else None

    async def record_equity_point(self, timestamp_ms, equity, paper_equity, daily_dd_pct, event_label=""):
        payload = dict(timestamp_ms=timestamp_ms,champion_equity=equity,shadow_equity=paper_equity,
                       daily_dd_pct=daily_dd_pct,event_label=event_label)
        async with self._write_lock:
            await self.conn.execute("INSERT OR REPLACE INTO equity_curve VALUES (?,?)",
                                    (timestamp_ms,json.dumps(payload)))
            await self.conn.commit()

    async def list_equity_curve(self, limit=200):
        rows = await (await self.conn.execute(
            "SELECT payload FROM equity_curve ORDER BY timestamp_ms DESC LIMIT ?",(limit,))).fetchall()
        return [json.loads(r["payload"]) for r in reversed(rows)]
