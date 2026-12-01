from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
from uuid import uuid4
from typing import Any

from backend.bridge.state_machine import IdempotentOrderStateMachine
from backend.core.config import BOT_ID, MAGIC, EnvSettings, TradingConfig, config_fingerprint
from backend.core.models import (AccountState, Bar, BridgeSyncRequest, BridgeSyncResponse,
    DecisionEvent, LivePosition, MarketRegime, MQLHardGuardTelemetry, OrderAction,
    OrderCommand, Side, TradeRecord, TradingMode, utc_now_ms)
from backend.core.safety import KillSwitchStore, entry_block_reason
from backend.engine.exit_policy import ProfitLock, evaluate, stage_stop
from backend.engine.filters import HTF_BUCKETS, ICHI_BUCKETS, SESSIONS, FilterLearner, decide
from backend.engine.signals import FEATURE_NAMES, select_candidate
from backend.ml.filter import CatBoostFilter
from backend.features.regime import classify_regime
from backend.features.ichimoku import htf_score
from backend.risk.manager import DEFAULT_SPECS, PortfolioRiskManager
from backend.risk.shields import MarketShields
from backend.storage.database import Database
from backend.strategies.registry import StrategySuite

BAR_BUFFER = 3000


@dataclass
class PaperPosition:
    symbol: str
    strategy_id: str
    regime: str
    side: str
    entry_price: float
    sl: float
    tp: float
    risk_dist: float
    volume: float
    open_time: int
    ml_confidence: float | None
    version_id: str
    spread_points: float
    entry_features: list[float]
    config_fingerprint: str = ""
    scored_model_id: str = ""
    paper_book: str = "RAW"
    paper_run_id: str = ""
    context: dict = field(default_factory=dict)
    tp_stages: list[float] = field(default_factory=list)
    peak_r: float = 0.
    mae_r: float = 0.


@dataclass
class PaperLedger:
    equity: float
    risk: PortfolioRiskManager
    day_start: float
    positions: dict[str,PaperPosition] = field(default_factory=dict)
    day: str = ""
    trades: int = 0
    wins: int = 0
    gross_win: float = 0.
    gross_loss: float = 0.
    pnl_r: float = 0.


class TradingOrchestrator:
    def __init__(self, config: TradingConfig, env: EnvSettings, db: Database):
        self.config, self.env, self.db = config, env, db
        self.suite = StrategySuite.from_config(config)
        self.specs = {s:DEFAULT_SPECS.get(s,DEFAULT_SPECS["XAUUSD"]).model_copy(
            update={"symbol":s,"broker_symbol":s+config.instruments.symbol_suffix},deep=True)
            for s in config.instruments.symbols}
        self.bars = {s:deque(maxlen=BAR_BUFFER) for s in self.specs}
        self.ticks = {}
        self.regimes = {s:MarketRegime.RANGING for s in self.specs}
        self.buy_pressure = {s:50 for s in self.specs}
        self.readiness = {s:35 for s in self.specs}
        self._tick_timestamps = deque(maxlen=60)
        self.ticks_per_sec = 0.
        self.shield_status = {s:"WAITING" for s in self.specs}
        self.account = AccountState()
        self.open_positions = []
        self.hard_guard = MQLHardGuardTelemetry()
        self.order_sm = IdempotentOrderStateMachine(config.instruments.order_ttl_ms)
        self.risk = PortfolioRiskManager(config.risk)
        self.paper_books = {name:PaperLedger(config.paper.start_equity,
            PortfolioRiskManager(config.risk.model_copy(update={"half_kelly_enabled":False})),config.paper.start_equity)
            for name in ("RAW","ML","CHALLENGER")}
        self.paper_run_id = uuid4().hex
        self.filter_learner = FilterLearner(min_samples=config.filters.min_samples)
        self.shields = MarketShields(config.shields)
        self.kill_store = KillSwitchStore(config.app.kill_switch_path)
        self.kill_state = self.kill_store.load()
        self.risk.killed = self.kill_state.engaged
        self.risk.paused = self.kill_state.engaged
        self.ml_labeler = CatBoostFilter()
        self.challenger_labeler = CatBoostFilter()
        self.model_selection = {}
        self.calibration_status = {"status":"WARMUP","paper_trades":0,"champion":None}
        self._training_task = None
        self.learned_costs = {}
        self.last_bridge_sync_ms = 0
        self.bridge_latency_ms = 0.
        self.scans_count = 0
        self.server_offset_sec = 0
        self.active_thought = "Waiting for M1 bars and a validated CatBoost candidate"
        self.recent_decisions = deque(maxlen=120)
        self.signal_diagnostics = deque(maxlen=200)
        self.ws_clients: set[Any] = set()
        self._sync_lock = asyncio.Lock()
        self._calibration_lock = asyncio.Lock()
        self._last_eq_record_ms = 0
        self._clock_ms = utc_now_ms
        self._radar_ichimoku = {}

    @property
    def model_id(self):
        return self.ml_labeler.metadata.get("model_id","NO_MODEL")

    @property
    def candidate_id(self):
        return self.challenger_labeler.metadata.get("model_id","")

    @property
    def paper_positions(self):
        return self.paper_books["RAW"].positions

    @property
    def paper_risk(self):
        return self.paper_books["RAW"].risk

    @property
    def paper_equity(self):
        return self.paper_books["RAW"].equity

    @paper_equity.setter
    def paper_equity(self,value):
        self.paper_books["RAW"].equity = value

    @property
    def paper_day(self):
        return self.paper_books["RAW"].day

    @paper_day.setter
    def paper_day(self,value):
        self.paper_books["RAW"].day = value

    @property
    def paper_day_start(self):
        return self.paper_books["RAW"].day_start

    @paper_day_start.setter
    def paper_day_start(self,value):
        self.paper_books["RAW"].day_start = value

    async def initialize_from_storage(self):
        for sym in self.specs:
            self.bars[sym].extend(await self.db.load_recent_bars(sym,limit=BAR_BUFFER))
        state = await self.db.get_kv("runtime") or {}
        filter_stats = await self.db.get_kv("filter_stats")
        if filter_stats:
            self.filter_learner.load(filter_stats)
        self.server_offset_sec = state.get("server_offset_sec",0)
        self.risk.paused = self.risk.paused or state.get("paused",False)
        self.risk.consecutive_losses = state.get("losses",0)
        self.risk.cooldown_until_ts = state.get("cooldown",0)
        self.order_sm.import_tracking(state.get("tracking"))
        await self._learn_broker_costs()
        paper = await self.db.get_kv("paper") or {}
        self.paper_equity = paper.get("equity",self.paper_equity)
        self.paper_day = paper.get("day","")
        self.paper_day_start = paper.get("day_start",self.paper_equity)
        self.paper_risk.consecutive_losses = paper.get("losses",0)
        self.paper_risk.cooldown_until_ts = paper.get("cooldown",0)
        for row in paper.get("positions",[]):
            pos = PaperPosition(**row)
            self.paper_positions[pos.symbol] = pos
        books = await self.db.get_kv("paper_books") or {}
        self.paper_run_id = books.get("run_id",self.paper_run_id)
        for name,saved in books.get("books",{}).items():
            if name not in self.paper_books:
                continue
            ledger = self.paper_books[name]
            ledger.equity,ledger.day_start,ledger.day = saved["equity"],saved["day_start"],saved.get("day","")
            ledger.risk.consecutive_losses = saved.get("losses",0)
            ledger.risk.cooldown_until_ts = saved.get("cooldown",0)
            ledger.positions = {p["symbol"]:PaperPosition(**p) for p in saved.get("positions",[])}
            for key in ("trades","wins","gross_win","gross_loss","pnl_r"):
                setattr(ledger,key,saved.get(key,0))
        selected = await self.db.get_kv("model_selection") or {}
        self.model_selection = selected
        self.calibration_status = await self.db.get_kv("calibration_status") or self.calibration_status
        for key,attribute in (("champion_id","ml_labeler"),("challenger_id","challenger_labeler")):
            if selected.get(key):
                try:
                    setattr(self,attribute,self._read_model(selected[key]))
                except (ValueError,OSError,KeyError):
                    selected[key] = None
                    if key=="champion_id":
                        selected["execution_approved"] = False
                    await self._ml_event("MODEL_REJECTED","Saved ML model failed integrity/schema/configuration checks")

    def _read_model(self,model_id):
        import re
        if not re.fullmatch(r"CB-[a-f0-9]{16}",model_id):
            raise ValueError("Invalid model identifier")
        root = Path(self.config.app.snapshots_dir).resolve()
        path = (root/model_id).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Model path escaped the bot model directory")
        model = CatBoostFilter.load(path,expected_features=FEATURE_NAMES)
        if model.metadata.get("model_id")!=model_id:
            raise ValueError("Model identifier mismatch")
        if model.metadata.get("config_fingerprint")!=config_fingerprint(self.config):
            raise ValueError("Strategy/risk/cost configuration differs from model validation")
        return model

    async def _ml_event(self,tag,message,**metadata):
        await self._log_decision(DecisionEvent(symbol="XAUUSD",category="AI",tag="ML "+tag,
            message=message,metadata={"book":"ALL",**metadata}))

    async def load_candidate(self,model_id):
        model = self._read_model(model_id)
        expected = self.model_id if self.ml_labeler.trained else "RAW"
        if model.metadata.get("comparison",{}).get("benchmark","RAW")!=expected:
            raise ValueError("Candidate was not evaluated against the current champion")
        if self.challenger_labeler.trained and self.candidate_id!=model_id:
            raise ValueError("An existing challenger is still under forward evaluation")
        self.challenger_labeler = model
        self.model_selection.update(challenger_id=model_id,loaded_at=utc_now_ms()//1000,
            candidate_status="SHADOWING",forward_run_id=self.paper_run_id)
        if self.ml_labeler.trained:
            self.paper_books["CHALLENGER"] = PaperLedger(self.config.paper.start_equity,
                PortfolioRiskManager(self.config.risk.model_copy(update={"half_kelly_enabled":False})),self.config.paper.start_equity)
        await self.db.set_kv("model_selection",self.model_selection)
        await self._ml_event("SHADOWING",f"{model_id} passed OOS and Monte Carlo; forward evaluation started")
        return model.diagnostics()

    async def shadow_status(self,*,reject=False):
        from backend.ml.training import metrics
        if not self.challenger_labeler.trained:
            return {"status":"NO_CHALLENGER"}
        loaded = self.model_selection.get("loaded_at",10**15)
        records = await self.db.list_trades(limit=100000,execution_origins=["PAPER"],
            paper_run_id=self.paper_run_id,opened_after=loaded,config_fingerprint=config_fingerprint(self.config))
        records = [t for t in records if t.execution_origin=="PAPER" and t.paper_run_id==self.paper_run_id
            and t.config_fingerprint==config_fingerprint(self.config) and t.open_time>=loaded
            and t.open_time>self.challenger_labeler.metadata["trained_through"]]
        trial_book = "CHALLENGER" if self.ml_labeler.trained else "ML"
        trial = sorted([t for t in records if t.paper_book==trial_book and t.scored_model_id==self.candidate_id],
                       key=lambda t:t.close_time)[:self.config.ml.forward_min_trades]
        evidence_end = max((t.close_time for t in trial),default=utc_now_ms()//1000)
        baseline = [t for t in records if t.paper_book==("ML" if self.ml_labeler.trained else "RAW")
            and t.close_time<=evidence_end
            and (not self.ml_labeler.trained or t.scored_model_id==self.model_id)]
        candidate = metrics([t.pnl_r for t in sorted(trial,key=lambda t:t.close_time)],self.config.risk.risk_per_trade_pct)
        benchmark = metrics([t.pnl_r for t in sorted(baseline,key=lambda t:t.close_time)],self.config.risk.risk_per_trade_pct)
        reason = None
        status = "SHADOWING"
        if candidate["trades"]>=self.config.ml.forward_min_trades:
            if candidate["profit_factor"]<self.config.ml.shadow_min_profit_factor or candidate["net_r"]<=0:
                reason = "Failed existing Live Shadow Arena profit-factor/positive-R gate"
            elif candidate["max_drawdown_pct"]>self.config.ml.oos_max_drawdown_pct:
                reason = "Failed existing Live Shadow Arena drawdown gate"
            elif candidate["net_r"]<=benchmark["net_r"]:
                reason = "Challenger did not beat champion" if self.ml_labeler.trained else "Initial ML did not beat deterministic engine"
            status = "REJECTED" if reason else "PENDING_APPROVAL"
        result = dict(status=status,candidate=candidate,benchmark=benchmark,reason=reason,
            benchmark_model=self.model_id if self.ml_labeler.trained else "RAW")
        self.model_selection["forward"] = result
        self.model_selection["candidate_status"] = status
        if reject and status=="REJECTED":
            rejected_id = self.candidate_id
            self.challenger_labeler = CatBoostFilter()
            self.model_selection["challenger_id"] = None
            await self._ml_event("CANDIDATE_REJECTED",f"{rejected_id}: {reason}")
        await self.db.set_kv("model_selection",self.model_selection)
        return result

    async def approve_model(self):
        if not self.challenger_labeler.trained:
            raise ValueError("No validated challenger")
        if self.challenger_labeler.metadata.get("config_fingerprint")!=config_fingerprint(self.config):
            raise ValueError("Challenger configuration changed; retraining required")
        expected = self.model_id if self.ml_labeler.trained else "RAW"
        if self.challenger_labeler.metadata.get("comparison",{}).get("benchmark","RAW")!=expected:
            raise ValueError("Challenger was not evaluated against the current champion")
        result = await self.shadow_status()
        if result["status"]!="PENDING_APPROVAL":
            raise ValueError(result.get("reason") or "Insufficient prospective shadow trades")
        history = self.model_selection.setdefault("history",[])
        history.append({"model_id":self.model_id if self.ml_labeler.trained else None,"status":"ARCHIVED"})
        self.ml_labeler = self.challenger_labeler
        self.challenger_labeler = CatBoostFilter()
        self.model_selection.update(champion_id=self.model_id,model_id=self.model_id,challenger_id=None,
            execution_approved=True,candidate_status="PROMOTED",promoted_at=utc_now_ms()//1000,
            peak_equity=self.paper_books["ML"].equity,max_drawdown_pct=0.)
        await self.db.set_kv("model_selection",self.model_selection)
        await self._ml_event("PROMOTED",f"{self.model_id} promoted; strategy parameters and trading mode are unchanged")
        return {"approved":True,"model_id":self.model_id,**result}

    async def _check_ml_rollback(self,current_equity):
        if not self.ml_labeler.trained:
            return
        peak = max(self.model_selection.get("peak_equity",current_equity),current_equity)
        dd = (peak-current_equity)/peak*100 if peak>0 else 0.
        self.model_selection.update(peak_equity=peak,max_drawdown_pct=max(dd,self.model_selection.get("max_drawdown_pct",0)))
        history = self.model_selection.get("history",[])
        if dd>=self.config.ml.rollback_live_dd_pct and history:
            previous = history.pop()
            failed = self.model_id
            self.ml_labeler = self._read_model(previous["model_id"]) if previous.get("model_id") else CatBoostFilter()
            self.model_selection.update(champion_id=self.model_id if self.ml_labeler.trained else None,
                model_id=self.model_id,execution_approved=self.ml_labeler.trained,peak_equity=current_equity,max_drawdown_pct=0.)
            await self._ml_event("AUTO_ROLLBACK",f"{failed}: drawdown {dd:.2f}% reached the existing rollback limit; restored {self.model_id}")
        await self.db.set_kv("model_selection",self.model_selection)

    async def calibrate_from_paper(self,force=False):
        if self._calibration_lock.locked():
            return {"status":"TRAINING"}
        async with self._calibration_lock:
            try:
                return await self._calibrate_from_paper(force)
            except Exception as exc:
                self.calibration_status.update(status="ERROR",reason=str(exc),finished_at=utc_now_ms()//1000)
                await self.db.set_kv("calibration_status",self.calibration_status)
                await self._ml_event("TRAINING_ERROR",str(exc))
                return self.calibration_status

    async def paper_training_records(self):
        fingerprint = config_fingerprint(self.config)
        cutoff = utc_now_ms()//1000-self.config.ml.lookback_days*86400
        records = await self.db.list_trades(limit=1000000,execution_origins=["PAPER"],paper_book="RAW",
            symbol="XAUUSD",opened_after=cutoff,closed_after=cutoff,config_fingerprint=fingerprint)
        records = [t for t in records if t.execution_origin=="PAPER" and t.paper_book=="RAW"
            and t.symbol=="XAUUSD" and t.open_time>=cutoff and t.close_time>=cutoff
            and t.config_fingerprint==fingerprint and len(t.entry_features)==len(FEATURE_NAMES)]
        return records

    async def get_training_status(self):
        from backend.ml.filter import Sample
        from backend.ml.training import training_readiness
        records = await self.paper_training_records()
        status = training_readiness([Sample(t.entry_features,t.open_time,t.close_time,t.pnl_r)
                                     for t in records], self.config)
        history = await self.replay_history_status()
        replay = self.calibration_status.get("replay",{})
        replay_current = (replay.get("config_fingerprint")==config_fingerprint(self.config)
                          and replay.get("capital")==self.config.paper.start_equity)
        if replay_current:
            status.update(samples=replay.get("training_samples",replay.get("trades",0)),
                          independent_entries=replay.get("independent_entries",0))
            status["can_train"] = replay.get("ready_for_training",False)
        busy = self._calibration_lock.locked() or bool(self._training_task and not self._training_task.done())
        status.update(status="TRAINING" if busy else "READY" if status["can_train"] else "WAITING_SAMPLES",
            can_train=status["can_train"] and not busy, lookback_days=self.config.ml.lookback_days,
            historical_replay_available=True, dataset_source="DETERMINISTIC_RAW_REPLAY" if replay_current else "CLOSED_RAW_PAPER",
            can_prepare=history["ready"] and not busy and self.config.app.trading_mode!=TradingMode.SIMULATOR, history=history,
            replay=replay if replay_current else None,
            phase=self.calibration_status.get("phase"),progress=self.calibration_status.get("progress"),
            bridge_connected=self.last_bridge_sync_ms>0 and utc_now_ms()-self.last_bridge_sync_ms<15000,
            paper_enabled=self.config.paper.enabled, paused=self.risk.paused, killed=self.risk.killed,
            last_started_at=self.calibration_status.get("started_at"),
            last_finished_at=self.calibration_status.get("finished_at"))
        if busy:
            status["reason"] = self.calibration_status.get("activity","Training is running")
        elif replay_current:
            status["reason"] = replay.get("reason",status["reason"])
        elif not history["ready"] and not status["can_train"]:
            status["reason"] = history["reason"]
        return status

    async def replay_history_status(self):
        from backend.ml.replay import history_readiness
        now = utc_now_ms()//1000//60*60
        bars = await self.db.load_bar_window("XAUUSD",now-35*86400+self.server_offset_sec,now+self.server_offset_sec)
        return history_readiness(bars,now,self.server_offset_sec)

    async def prepare_raw_replay(self):
        import json
        import threading
        from backend.ml.replay import history_readiness, replay_key, run_replay
        from backend.ml.filter import Sample
        from backend.ml.training import training_readiness
        now = utc_now_ms()//1000//60*60
        cutoff = now-28*86400
        offset = self.server_offset_sec
        bars = await self.db.load_bar_window("XAUUSD",now-35*86400+offset,now+offset)
        history = history_readiness(bars,now,offset)
        if not history["ready"]:
            return None
        cfg = self.config.model_copy(deep=True)
        spec = self.specs["XAUUSD"].model_copy(deep=True)
        costs = {k:v for k,v in self.paper_costs("XAUUSD").items()
                 if k in ("commission_per_lot","slippage_points")}
        news = self.shields.news_events()
        key = replay_key(bars,cfg,spec,offset,cutoff,now,costs,news)
        cache = Path(cfg.app.database_path).parent/"raw-replay.json"
        dataset = None
        if cache.exists():
            try:
                saved = json.loads(cache.read_text(encoding="utf-8"))
                if saved.get("key")==key:
                    dataset = saved["dataset"]
            except (OSError,ValueError,KeyError):
                pass
        self.calibration_status.update(phase="REPLAY",activity="Replaying 28 days through the deterministic Raw engine",
                                       progress={"processed":0,"total":len(bars),"closed_trades":0})
        await self._ml_event("REPLAY","Replaying Gold M1 history through the existing Raw engine; paper accounts are unaffected")
        if dataset is None:
            loop = asyncio.get_running_loop()
            cancel = threading.Event()
            def progress(value):
                loop.call_soon_threadsafe(self.calibration_status.update, {"progress":value})
            try:
                dataset = await asyncio.to_thread(run_replay,bars,cfg,spec,offset,cutoff,now,costs,
                                                   news=news,progress=progress,cancel=cancel)
            finally:
                cancel.set()
            if config_fingerprint(cfg)!=config_fingerprint(self.config) or cfg.paper.start_equity!=self.config.paper.start_equity:
                raise ValueError("Configuration changed during replay; discard and retry")
            cache.parent.mkdir(parents=True,exist_ok=True)
            temporary = cache.with_suffix(".json.tmp")
            temporary.write_text(json.dumps({"key":key,"dataset":dataset}),encoding="utf-8")
            temporary.replace(cache)
        samples = [Sample(**row) for row in dataset["samples"]]
        ready = training_readiness(samples,cfg)
        summary = {k:v for k,v in dataset.items() if k!="samples"}
        summary.update(independent_entries=ready["independent_entries"],ready_for_training=ready["can_train"],reason=ready["reason"])
        self.calibration_status["replay"] = summary
        await self.db.set_kv("calibration_status",self.calibration_status)
        await self._ml_event("REPLAY_COMPLETE",f"Raw replay complete: {len(samples)} closed outcomes; {ready['reason']}")
        return samples,summary

    async def _calibrate_from_paper(self,force=False):
        from backend.ml.filter import Sample
        from backend.ml.training import train_candidate, training_readiness
        fingerprint = config_fingerprint(self.config)
        records = await self.paper_training_records()
        self.calibration_status.update(started_at=utc_now_ms()//1000,finished_at=None)
        replay = await self.prepare_raw_replay() if self.config.app.trading_mode!=TradingMode.SIMULATOR else None
        if replay is None and not records:
            history = await self.replay_history_status()
            self.calibration_status.update(status="WAITING_HISTORY",phase="HISTORY",activity=history["reason"],
                result={"status":"HOLD","reason":history["reason"],"samples":0},paper_trades=0,
                finished_at=utc_now_ms()//1000)
            await self.db.set_kv("calibration_status",self.calibration_status)
            return self.calibration_status
        self.calibration_status["paper_trades"] = len(records)
        previous = self.calibration_status.get("last_attempt_samples",0)
        if replay is None and not force and len(records)-previous<self.config.ml.min_new_paper_trades:
            self.calibration_status.update(status="WARMUP",lookback_days=28)
            await self.db.set_kv("calibration_status",self.calibration_status)
            return self.calibration_status
        self.calibration_status.update(status="TRAINING",last_attempt_samples=len(records),lookback_days=28,
                                       started_at=utc_now_ms()//1000,finished_at=None)
        samples = [Sample(t.entry_features,t.open_time,t.close_time,t.pnl_r) for t in records]
        provenance = None
        if replay is not None:
            historical,provenance = replay
            # Prefer actual Raw paper outcomes from their first eligible entry onward.
            # Purge replay labels crossing that boundary instead of double-counting
            # the same market interval as both historical and prospective evidence.
            boundary = min((s.start for s in samples),default=float("inf"))
            historical = [s for s in historical if s.end<boundary]
            paper_count = len(samples)
            samples = historical+samples
            provenance = {**provenance,"replay_samples":len(historical),"paper_samples":paper_count,
                          "source":"DETERMINISTIC_RAW_REPLAY_WITH_FORWARD_PAPER" if paper_count else provenance["source"],
                          "forward_boundary":None if not paper_count else boundary}
            ready = training_readiness(samples,self.config)
            self.calibration_status.setdefault("replay",dict(provenance)).update(training_samples=len(samples),
                source=provenance["source"],
                replay_samples=len(historical),paper_samples=paper_count,
                independent_entries=ready["independent_entries"],ready_for_training=ready["can_train"],reason=ready["reason"])
        self.calibration_status.update(phase="FIT",activity=f"Validating and training CatBoost on {len(samples)} Raw outcomes",
                                       last_attempt_samples=len(samples))
        await self._ml_event("TRAINING",f"{'Manual' if force else 'Daily'} training: {len(samples)} Raw outcomes from {'historical replay' if provenance else 'closed paper'} in the last 28 days")
        champion = self.ml_labeler if not self.model_block_reason() else None
        arguments = [samples,self.config.model_copy(deep=True),Path(self.config.app.snapshots_dir),champion]
        if provenance is not None:
            arguments.append(provenance)
        result = await asyncio.to_thread(train_candidate,*arguments)
        self.calibration_status.update(status=result.get("status","HOLD"),result=result,paper_trades=len(records),
                                       finished_at=utc_now_ms()//1000)
        self.calibration_status.update(phase="COMPLETE",activity=result.get("reason") or "Training attempt completed")
        if result.get("offline_passed") and fingerprint==config_fingerprint(self.config):
            if not self.challenger_labeler.trained:
                async with self._sync_lock:
                    await self.load_candidate(result["model_id"])
            else:
                await self._ml_event("CANDIDATE_QUEUED",f"{result['model_id']} passed; current challenger remains frozen for forward evaluation")
        else:
            await self._ml_event("WARMUP" if result.get("status")=="HOLD" else "CANDIDATE_REJECTED",
                result.get("reason") or "Candidate did not beat the benchmark or pass existing gates")
        await self.db.set_kv("calibration_status",self.calibration_status)
        return self.calibration_status

    async def _log_decision(self,event):
        self.recent_decisions.appendleft(event)
        await self.db.save_decision(event)

    async def _save_runtime(self):
        await self.db.set_kv("runtime",dict(tracking=self.order_sm.export_tracking(),
            server_offset_sec=self.server_offset_sec,paused=self.risk.paused,
            losses=self.risk.consecutive_losses,cooldown=self.risk.cooldown_until_ts))
        await self.db.set_kv("paper",dict(equity=self.paper_equity,day=self.paper_day,
            day_start=self.paper_day_start,positions=[asdict(p) for p in self.paper_positions.values()],
            losses=self.paper_risk.consecutive_losses,cooldown=self.paper_risk.cooldown_until_ts))
        await self.db.set_kv("paper_books",{"run_id":self.paper_run_id,"books":{
            name:dict(equity=ledger.equity,day=ledger.day,day_start=ledger.day_start,
                positions=[asdict(p) for p in ledger.positions.values()],losses=ledger.risk.consecutive_losses,
                cooldown=ledger.risk.cooldown_until_ts,trades=ledger.trades,wins=ledger.wins,
                gross_win=ledger.gross_win,gross_loss=ledger.gross_loss,pnl_r=ledger.pnl_r)
            for name,ledger in self.paper_books.items()}})

    async def reset_paper_capital(self,capital):
        from backend.core.config import save_local_config
        if not 1<=capital<=1_000_000_000:
            raise ValueError("Paper capital must be between 1 and 1,000,000,000")
        self.config.paper.start_equity = float(capital)
        self.paper_run_id = uuid4().hex
        self.paper_books = {name:PaperLedger(float(capital),
            PortfolioRiskManager(self.config.risk.model_copy(update={"half_kelly_enabled":False})),float(capital))
            for name in ("RAW","ML","CHALLENGER")}
        self.model_selection.update(loaded_at=utc_now_ms()//1000,forward_run_id=self.paper_run_id,peak_equity=float(capital),max_drawdown_pct=0.)
        if self.challenger_labeler.trained:
            self.model_selection["candidate_status"] = "SHADOWING"
        save_local_config("paper",self.config.paper.model_dump())
        await self.db.set_kv("model_selection",self.model_selection)
        await self._save_runtime()
        await self._log_decision(DecisionEvent(symbol="XAUUSD",category="EXEC",tag="PAPER CAPITAL",
            message=f"Both paper books restarted at {capital:.2f}; closed Raw training history retained",
            metadata={"book":"ALL"}))
        return {"capital":capital,"run_id":self.paper_run_id}

    def model_block_reason(self):
        if not self.ml_labeler.trained:
            return "ML_MODEL_NOT_READY"
        if self.ml_labeler.metadata.get("config_fingerprint") != config_fingerprint(self.config):
            return "ML_CONFIG_CHANGED"
        return None

    def ensure_symbol(self,symbol):
        if symbol!="XAUUSD" or symbol in self.specs:
            return
        self.config.instruments.symbols.append(symbol)
        self.specs[symbol] = DEFAULT_SPECS.get(symbol,DEFAULT_SPECS["XAUUSD"]).model_copy(
            update={"symbol":symbol,"broker_symbol":symbol},deep=True)
        self.bars[symbol] = deque(maxlen=BAR_BUFFER)
        self.regimes[symbol] = MarketRegime.RANGING
        self.readiness[symbol],self.buy_pressure[symbol],self.shield_status[symbol] = 35,50,"CLEAR"

    def entry_block_reason(self):
        if self.risk.killed:
            return "KILL_SWITCH_ACTIVE"
        if self.risk.paused:
            return "ENGINE_PAUSED"
        model_block = self.model_block_reason()
        if model_block:
            return model_block
        reason = entry_block_reason(mode=self.config.app.trading_mode,account_is_demo=self.account.is_demo,
            allow_live_trading=self.env.allow_live_trading,killed=self.risk.killed)
        if reason:
            return reason
        if not self.model_selection.get("execution_approved") and self.config.app.trading_mode!=TradingMode.SIMULATOR:
            return "ML_FORWARD_APPROVAL_REQUIRED"
        if self.account.margin_mode!="HEDGING":
            return "HEDGING_ACCOUNT_REQUIRED"
        return None

    async def handle_bridge_sync(self,req:BridgeSyncRequest):
        if req.bot_id!=BOT_ID or req.magic!=MAGIC:
            raise ValueError("Bridge identity/magic mismatch: use MaxTradingBotBridge on port 8766")
        if any(p.magic!=MAGIC for p in req.positions):
            raise ValueError("Bridge reported a position owned by another EA")
        async with self._sync_lock:
            req = req.model_copy(update={
                "ticks":[t for t in req.ticks if t.bid>0 and t.ask>=t.bid],
                "symbol_specs":[s for s in req.symbol_specs if s.point>0 and s.tick_size>0 and s.tick_value>0],
                "closed_bars":[b for b in req.closed_bars if min(b.open,b.high,b.low,b.close)>0],
                "history_bars":[b for b in req.history_bars if min(b.open,b.high,b.low,b.close)>0]})
            for symbol in {s.symbol for s in req.symbol_specs+req.ticks+req.closed_bars+req.history_bars}:
                self.ensure_symbol(symbol)
            start = time.perf_counter()
            now_ms = utc_now_ms()
            now = now_ms//1000
            self.last_bridge_sync_ms = now_ms
            self.account = req.account
            if req.hard_guard:
                self.hard_guard = req.hard_guard
            for spec in req.symbol_specs:
                if spec.symbol in self.specs:
                    self.specs[spec.symbol] = spec
            if req.symbol_specs:
                await self.db.set_kv("symbol_specs",{s:v.model_dump() for s,v in self.specs.items()})
            if req.server_utc_offset_sec is not None:
                self.server_offset_sec = req.server_utc_offset_sec
            if req.calendar is not None:
                self.shields.set_live_news([dict(title=e.title,currencies=[e.currency],
                    timestamp_utc=datetime.fromtimestamp(e.time_utc,timezone.utc).isoformat())
                    for e in req.calendar],now)
            self.order_sm.process_acks(req.acks)
            self.open_positions,closed = self.order_sm.reconcile_positions(req.positions,self.specs,self.model_id,
                now,req.broker_closes)
            for trade in closed:
                trade.execution_origin = ("SIMULATOR" if self.config.app.trading_mode==TradingMode.SIMULATOR
                    else "MT5_DEMO" if self.account.is_demo and trade.broker_verified
                    else "MT5_REAL" if trade.broker_verified else "UNKNOWN")
                if await self.db.save_trade(trade):
                    self.risk.record_trade_outcome(trade.pnl_money,trade.close_time)
                self.order_sm.mark_close_persisted(trade.ticket)
            if closed:
                await self._learn_broker_costs(closed)
                if self.config.app.trading_mode in (TradingMode.MT5_DEMO,TradingMode.MT5_LIVE):
                    await self._check_ml_rollback(self.account.equity)
            for tick in req.ticks:
                if tick.symbol not in self.specs:
                    continue
                previous = self.ticks.get(tick.symbol)
                if previous:
                    delta = 3 if tick.bid>previous.bid else -3 if tick.bid<previous.bid else 0
                    self.buy_pressure[tick.symbol] = max(18,min(84,self.buy_pressure[tick.symbol]+delta))
                self._tick_timestamps.append(now_ms)
                self.ticks_per_sec = sum(t>=now_ms-1000 for t in self._tick_timestamps)
                self.ticks[tick.symbol] = tick
                self.shields.record_spread(tick.symbol,tick.spread_points)
                await self._update_paper_position(tick,now)
            history = [b for b in req.history_bars if b.symbol in self.bars and b.timeframe=="M1"]
            if history:
                await self.db.save_bars(history)
                for sym in {b.symbol for b in history}:
                    merged = {b.timestamp:b for b in self.bars[sym]}
                    merged.update({b.timestamp:b for b in history if b.symbol==sym})
                    self.bars[sym] = deque([merged[t] for t in sorted(merged)][-BAR_BUFFER:],maxlen=BAR_BUFFER)
            for bar in sorted(req.closed_bars,key=lambda b:(b.timestamp,b.symbol)):
                if bar.symbol not in self.bars or bar.timeframe!="M1":
                    continue
                buf = self.bars[bar.symbol]
                if buf and bar.timestamp<=buf[-1].timestamp:
                    continue
                await self.db.save_bars([bar])
                buf.append(bar)
                await self._evaluate_symbol_on_bar_close(bar,now)
            await self._manage_open_positions(now)
            await self._save_runtime()
            if now_ms-self._last_eq_record_ms>=5000:
                self._last_eq_record_ms = now_ms
                await self.db.record_equity_point(now_ms,self.account.equity,self.paper_equity,self.account.daily_dd_pct)
            commands = self.order_sm.pop_commands_for_dispatch(now_ms,block_entries_reason=self.entry_block_reason())
            for cmd,reason in self.order_sm.last_blocked:
                await self._log_decision(DecisionEvent(symbol=cmd.symbol,category="BLOCK",tag="SAFETY RAIL",message=reason))
            self.bridge_latency_ms = round((time.perf_counter()-start)*1000,2)
            if self.ws_clients:
                await self.broadcast_state()
            ids = {p.ticket for p in req.positions}
            return BridgeSyncResponse(commands=commands,paused=self.risk.paused,killed=self.risk.killed,
                pending_close_ids=[m.position_id for t,m in self.order_sm.active_positions.items()
                                   if t not in ids and m.position_id])

    def paper_costs(self, symbol: str) -> dict[str, Any]:
        """Costs used for paper trades on ``symbol``, and where each number comes from."""
        p = self.config.paper
        learned = self.learned_costs.get(symbol)
        spec = self.specs.get(symbol)
        if p.commission_per_lot is not None:
            comm, comm_src = p.commission_per_lot, "manual"
        elif learned:
            comm, comm_src = learned["commission_per_lot"], "mt5"
        else:
            comm, comm_src = (spec.commission_per_lot if spec else 0.0), "default"
        if p.slippage_points is not None:
            slip, slip_src = p.slippage_points, "manual"
        elif learned:
            slip, slip_src = learned["slippage_points"], "mt5"
        else:
            slip, slip_src = 0.0, "default"
        tick = self.ticks.get(symbol)
        quote_age = max(0, utc_now_ms()-tick.timestamp_ms) if tick else None
        money_per_price = spec.tick_value/spec.tick_size if spec and spec.tick_size > 0 else None
        spread_price = (tick.ask-tick.bid if tick and tick.bid > 0 and tick.ask >= tick.bid
                        and quote_age <= 15000 else None)
        spread_cost = spread_price*money_per_price if spread_price is not None and money_per_price else None
        slip_cost = 2*float(slip)*spec.point*money_per_price if spec and money_per_price else None
        return {
            "symbol": symbol,
            "commission_per_lot": float(comm),
            "commission_source": comm_src,
            "spread_cost_per_lot": round(spread_cost, 6) if spread_cost is not None else None,
            "slippage_cost_per_lot": round(slip_cost, 6) if slip_cost is not None else None,
            "total_cost_per_lot": round(spread_cost+float(comm)+slip_cost, 6)
                if spread_cost is not None and slip_cost is not None else None,
            "quote_age_ms": quote_age,
            "slippage_points": float(slip),
            "slippage_source": slip_src,
            "mt5_trades": int(learned["trades"]) if learned else 0,
        }

    def _entry_filter(self,ctx,*,strategy_id="",regime=""):
        f = self.config.filters
        self.filter_learner.min_samples = f.min_samples
        return decide(self.filter_learner,htf_mode=f.htf_mode,htf_timeframe=f.htf_timeframe,
            session_mode="on" if self.config.shields.preferred_sessions_only and f.session_mode=="off" else f.session_mode,
            blocked_sessions=f.blocked_sessions,m15=ctx.get("htf_m15",0),h1=ctx.get("htf_h1",0),session=ctx.get("session",""),
            ichimoku_mode=f.ichimoku_mode,ichi=ctx.get("ichi_m15",0),ichi_threshold=f.ichimoku_threshold,
            strategy_id=strategy_id,regime=regime,trend_strategies_require_htf=f.trend_strategies_require_htf,
            block_breakout_in_ranging=f.block_breakout_in_ranging)

    async def _evaluate_symbol_on_bar_close(self,bar,now):
        self.scans_count += 1
        sym = bar.symbol
        tick = self.ticks.get(sym)
        if tick is None or abs(self._clock_ms()-tick.timestamp_ms)>15000:
            return
        assessment = classify_regime(list(self.bars[sym])[-600:])
        if assessment is None:
            return
        self.regimes[sym] = assessment.regime
        self.readiness[sym] = max(18,min(79,int(assessment.indicators.adx14*1.4)))
        self.shields.record_bar_for_shock(sym,bar,assessment.indicators.atr14,now)
        verdict = self.shields.evaluate(sym,tick.spread_points,datetime.fromtimestamp(now,timezone.utc))
        self.shield_status[sym] = verdict.reason_code
        if verdict.should_flatten and self.open_positions:
            await self.trigger_flatten_all("FRIDAY_CLOSE_FLATTEN")
            return
        if not verdict.allowed or self.risk.killed or self.risk.paused:
            self.active_thought = f"{sym}: {verdict.reason_code}"
            return
        candidate,reason = select_candidate(self.suite,self.config,list(self.bars[sym]),
            self.specs[sym],tick.spread_points,self.server_offset_sec)
        self.active_thought = f"{sym}: {reason}"
        if candidate is None:
            return
        if self.config.app.trading_mode in (TradingMode.SHADOW_ONLY,TradingMode.SIMULATOR):
            await self._consider_entry(candidate,now,"RAW",None)
            ml_model = self.ml_labeler if not self.model_block_reason() else self.challenger_labeler
            if ml_model.trained:
                await self._consider_entry(candidate,now,"ML",ml_model)
            else:
                await self._ml_event("WARMUP","Raw Only runs; Raw + ML is waiting for a validated ML candidate",book="ML")
            if self.ml_labeler.trained and self.challenger_labeler.trained:
                await self._consider_entry(candidate,now,"CHALLENGER",self.challenger_labeler)
        elif not self.entry_block_reason():
            await self._consider_entry(candidate,now,None,self.ml_labeler)

    async def _consider_entry(self,candidate,now,book,model):
        sig = candidate.signal
        sym = sig.symbol
        spec,tick = self.specs[sym],self.ticks[sym]
        probability = None
        if model is not None:
            if model.metadata.get("config_fingerprint")!=config_fingerprint(self.config):
                await self._ml_event("CONFIG_CHANGED",f"{book or 'BROKER'}: model validation no longer matches settings",book=book or "ML")
                return
            try:
                probability = model.predict(candidate.features)
            except (ValueError,RuntimeError):
                await self._ml_event("INFERENCE_ERROR",f"{book or 'BROKER'} entry withheld; Raw Only is unaffected",book=book or "ML")
                return
            accepted = probability>=self.config.ml.min_probability
            await self._ml_event("ACCEPT" if accepted else "REJECT",
                f"{book or 'BROKER'} {sig.strategy_id} {sig.side.value}: P={probability:.4f}, threshold={self.config.ml.min_probability:.4f}",
                book=book or "ML",model_id=model.metadata["model_id"],probability=probability)
            self.signal_diagnostics.appendleft(dict(symbol=sym,strategy_id=sig.strategy_id,side=sig.side.value,
                probability=probability,cutoff=self.config.ml.min_probability,status="PASS" if accepted else "ML_FILTER",
                model_id=model.metadata["model_id"],book=book or "BROKER"))
            if not accepted:
                return
        if book:
            ledger = self.paper_books[book]
            if not self.config.paper.enabled or sym in ledger.positions:
                return
            day = datetime.fromtimestamp(now,timezone.utc).date().isoformat()
            if ledger.day!=day:
                ledger.day,ledger.day_start = day,ledger.equity
            positions = [LivePosition(ticket=i+1,symbol=p.symbol,side=p.side,volume=p.volume,
                open_price=p.entry_price,current_price=p.entry_price) for i,p in enumerate(ledger.positions.values())]
            floating = sum(self._paper_pnl(p,self.ticks[p.symbol].bid if p.side=="BUY" else self.ticks[p.symbol].ask)
                for p in ledger.positions.values() if p.symbol in self.ticks)
            account = AccountState(balance=ledger.equity,equity=ledger.equity+floating,day_start_equity=ledger.day_start)
            risk = ledger.risk
        else:
            if self.entry_block_reason() or self.order_sm.has_inflight_open(sym):
                return
            account,positions,risk = self.account,list(self.open_positions),self.risk
            for record in self.order_sm._orders.values():
                if record.command.action==OrderAction.OPEN and record.status.value in ("PENDING_DISPATCH","IN_FLIGHT"):
                    c = record.command
                    positions.append(LivePosition(ticket=-len(positions)-1,symbol=c.symbol,side=c.side,
                        volume=c.volume,open_price=c.expected_price,current_price=c.expected_price))
        decision = risk.evaluate_entry(sig,account,positions,spec,tick.spread_points,probability or .5,1.,now,
            commission_per_lot=self.paper_costs(sym)["commission_per_lot"])
        if not decision.approved:
            await self._log_decision(DecisionEvent(symbol=sym,category="BLOCK",tag=decision.reason_code,
                message=f"{book or 'BROKER'}: {decision.detail}",metadata={"book":book or "ML"}))
            return
        slip = self.paper_costs(sym)["slippage_points"]*spec.point
        entry = tick.ask+slip if sig.side==Side.BUY else tick.bid-slip
        if book:
            loss = (abs(entry-decision.adjusted_sl)/spec.tick_size*spec.tick_value+
                    self.paper_costs(sym)["commission_per_lot"])*decision.volume
            if loss>account.equity*decision.risk_pct_used/100+1e-8:
                await self._log_decision(DecisionEvent(symbol=sym,category="BLOCK",tag="ACTUAL_RISK_BUDGET",
                    message=f"{book}: minimum lot and costs risk {loss:.2f}, budget {account.equity*decision.risk_pct_used/100:.2f}",
                    metadata={"book":book}))
                return
        filtered = self._entry_filter(candidate.context,strategy_id=sig.strategy_id,regime=sig.regime.value)
        if filtered.code:
            return
        if book:
            ledger.positions[sym] = PaperPosition(symbol=sym,strategy_id=sig.strategy_id,regime=sig.regime.value,
                side=sig.side.value,entry_price=entry,sl=decision.adjusted_sl,tp=decision.adjusted_tp,
                risk_dist=abs(entry-decision.adjusted_sl),volume=decision.volume,open_time=now,
                ml_confidence=probability,version_id=model.metadata["model_id"] if model else "RULES-"+config_fingerprint(self.config)[:16],
                config_fingerprint=config_fingerprint(self.config),scored_model_id=model.metadata["model_id"] if model else "",
                context=candidate.context,paper_book=book,paper_run_id=self.paper_run_id,
                spread_points=tick.spread_points,entry_features=candidate.features,tp_stages=sig.tp_stages)
        else:
            command = OrderCommand(action=OrderAction.OPEN,symbol=sym,broker_symbol=spec.broker_symbol,
                side=sig.side,volume=decision.volume,sl=decision.adjusted_sl,tp=decision.adjusted_tp,
                expected_price=entry,magic=MAGIC,strategy_id=sig.strategy_id)
            self.order_sm.enqueue(command,strategy_id=sig.strategy_id,regime=sig.regime,
                ml_confidence=probability,spread_at_entry=tick.spread_points,
                entry_features=candidate.features,tp_stages=sig.tp_stages)
        await self._log_decision(DecisionEvent(symbol=sym,category="EXEC",tag="ENTRY",
            strategy_id=sig.strategy_id,side=sig.side.value,
            message=f"{book or 'BROKER'} {sig.side.value}; {decision.detail}",metadata={"book":book or "ML"}))

    def _policy(self):
        e = self.config.exits
        return ProfitLock(e.be_at_r,e.be_offset_r,e.trail_start_r,e.trail_dist_r)

    def _paper_pnl(self,p,price):
        spec = self.specs[p.symbol]
        direction = 1 if p.side=="BUY" else -1
        slip = self.paper_costs(p.symbol)["slippage_points"]*spec.point
        return ((price-direction*slip-p.entry_price)*direction/spec.tick_size*spec.tick_value
            -self.paper_costs(p.symbol)["commission_per_lot"])*p.volume

    async def _update_paper_position(self,tick,now):
        for book in self.paper_books:
            await self._update_paper_book_position(tick,now,book)

    async def _update_paper_book_position(self,tick,now,book):
        ledger = self.paper_books[book]
        p = ledger.positions.get(tick.symbol)
        if p is None:
            return
        spec = self.specs[p.symbol]
        direction = 1 if p.side=="BUY" else -1
        price = tick.bid if direction>0 else tick.ask
        r = (price-p.entry_price)*direction/p.risk_dist
        p.peak_r,p.mae_r = max(p.peak_r,r),min(p.mae_r,r)
        hit_sl = (price-p.sl)*direction<=0
        hit_tp = (price-p.tp)*direction>=0
        timed_out = now-p.open_time>=self.config.paper.max_hold_min*60
        if not (hit_sl or hit_tp or timed_out or self.risk.killed):
            action,new_sl = evaluate(self._policy(),side=Side(p.side),entry=p.entry_price,risk=p.risk_dist,
                price=price,peak_r=p.peak_r,sl=p.sl,spread_px=tick.ask-tick.bid,
                commission_px=self.paper_costs(p.symbol)["commission_per_lot"]*spec.tick_size/spec.tick_value)
            if p.tp_stages:
                staged = stage_stop(side=Side(p.side),entry=p.entry_price,stages=p.tp_stages,
                    peak_price=p.entry_price+direction*p.peak_r*p.risk_dist,sl=new_sl,
                    cost_px=tick.ask-tick.bid+self.paper_costs(p.symbol)["commission_per_lot"]*spec.tick_size/spec.tick_value)
                if staged is not None:
                    action,new_sl = "MOVE_SL",staged
            if action=="MOVE_SL" and (price-new_sl)*direction>spec.stops_level*spec.point:
                p.sl = round(new_sl,spec.digits)
            return
        pnl = round(self._paper_pnl(p,price),2)
        exit_price = price-direction*self.paper_costs(p.symbol)["slippage_points"]*spec.point
        trade = TradeRecord(trade_id=f"PAPER-{p.paper_run_id}-{book}-{p.version_id}-{p.symbol}-{p.open_time}",
            execution_origin="SIMULATOR" if self.config.app.trading_mode==TradingMode.SIMULATOR else "PAPER",
            config_fingerprint=p.config_fingerprint,scored_model_id=p.scored_model_id,
            paper_book=book,paper_run_id=p.paper_run_id,
            version_id=p.version_id,symbol=p.symbol,strategy_id=p.strategy_id,
            regime=p.regime,side=p.side,volume=p.volume,entry_price=p.entry_price,exit_price=exit_price,
            sl_price=p.sl,tp_price=p.tp,open_time=p.open_time,close_time=now,pnl_money=pnl,
            pnl_r=pnl/(p.risk_dist/spec.tick_size*spec.tick_value*p.volume),mae_r=p.mae_r,mfe_r=p.peak_r,
            spread_at_entry=p.spread_points,slippage_points=self.paper_costs(p.symbol)["slippage_points"],
            commission=-self.paper_costs(p.symbol)["commission_per_lot"]*p.volume,
            ml_confidence=p.ml_confidence,entry_features=p.entry_features,
            exit_reason="KILL_SWITCH" if self.risk.killed else "SL" if hit_sl else "TP" if hit_tp else "TIME_EXPIRY")
        if await self.db.save_trade(trade):
            ledger.equity += pnl
            ledger.trades += 1
            ledger.wins += int(pnl>0)
            ledger.gross_win += max(pnl,0)
            ledger.gross_loss += max(-pnl,0)
            ledger.pnl_r += trade.pnl_r
            ledger.risk.record_trade_outcome(pnl,now)
            if book=="RAW" and p.context.get("session"):
                self.filter_learner.record(p.context["htf_m15"],p.context["htf_h1"],p.context["session"],trade.pnl_r,
                                           ichi=p.context.get("ichi_m15",0))
                await self.db.set_kv("filter_stats",self.filter_learner.to_dict())
        ledger.positions.pop(p.symbol)
        await self._log_decision(DecisionEvent(symbol=p.symbol,category="EXEC",tag=trade.exit_reason,
            message=f"{book} paper closed {pnl:+.2f}",metadata={"pnl":pnl,"pnl_r":trade.pnl_r,"book":book}))
        if self.challenger_labeler.trained and p.scored_model_id==self.candidate_id:
            await self.shadow_status(reject=True)
        if book=="ML" and self.ml_labeler.trained:
            await self._check_ml_rollback(ledger.equity)

    async def _manage_open_positions(self,now):
        for pos in self.open_positions:
            meta = self.order_sm.active_positions.get(pos.ticket)
            if meta is None:
                continue
            spec = self.specs[pos.symbol]
            tick = self.ticks.get(pos.symbol)
            if tick is None:
                continue
            action,new_sl = evaluate(self._policy(),side=pos.side,entry=meta.entry_price,
                risk=meta.initial_risk_price,price=pos.current_price,peak_r=meta.mfe_r,sl=pos.sl,
                spread_px=tick.ask-tick.bid,
                commission_px=self.paper_costs(pos.symbol)["commission_per_lot"]*spec.tick_size/spec.tick_value)
            if meta.tp_stages:
                sign = 1 if pos.side==Side.BUY else -1
                staged = stage_stop(side=pos.side,entry=meta.entry_price,stages=meta.tp_stages,
                    peak_price=meta.entry_price+sign*meta.mfe_r*meta.initial_risk_price,sl=new_sl)
                if staged is not None:
                    action,new_sl = "MOVE_SL",staged
            direction = 1 if pos.side==Side.BUY else -1
            new_sl = round(new_sl,spec.digits)
            if (action=="MOVE_SL" and abs(new_sl-meta.last_sl_request)>=spec.point*.9
                and (pos.current_price-new_sl)*direction>max(spec.stops_level,spec.freeze_level)*spec.point):
                self.order_sm.enqueue(OrderCommand(action=OrderAction.MODIFY,symbol=pos.symbol,
                    broker_symbol=spec.broker_symbol,ticket=pos.ticket,sl=new_sl,tp=pos.tp,magic=MAGIC))
                meta.last_sl_request = new_sl
                meta.exit_action = pos.exit_action = "TRAIL" if meta.mfe_r>=self.config.exits.trail_start_r else "BREAKEVEN"

    def release_kill_switch(self):
        self.kill_state = self.kill_store.release()
        self.risk.killed = False
        self.risk.paused = True

    async def trigger_flatten_all(self,reason="MANUAL_KILL"):
        self.risk.killed = self.risk.paused = True
        self.kill_state = self.kill_store.engage(reason)
        self.order_sm.enqueue(OrderCommand(action=OrderAction.FLATTEN_ALL,symbol="ALL",magic=MAGIC,
            expires_at_ms=utc_now_ms()+10000))
        for tick in list(self.ticks.values()):
            await self._update_paper_position(tick,utc_now_ms()//1000)
        await self._save_runtime()

    async def trigger_manual_close(self,ticket):
        pos = next((p for p in self.open_positions if p.ticket==ticket and p.magic==MAGIC),None)
        if pos is None:
            return False
        self.order_sm.enqueue(OrderCommand(action=OrderAction.CLOSE,symbol=pos.symbol,
            broker_symbol=self.specs[pos.symbol].broker_symbol,ticket=ticket,magic=MAGIC,
            expires_at_ms=utc_now_ms()+5000))
        return True

    def get_live_state_snapshot(self):
        now = utc_now_ms()
        stale = (now-self.last_bridge_sync_ms)/1000 if self.last_bridge_sync_ms else 9999
        radar = []
        for sym,spec in self.specs.items():
            tick = self.ticks.get(sym)
            bars = list(self.bars[sym])
            signature = tuple((b.timestamp,b.high,b.low,b.close) for b in bars)
            cached = self._radar_ichimoku.get(sym)
            if cached is None or cached[0]!=signature:
                cached = (signature,htf_score(bars,15))
                self._radar_ichimoku[sym] = cached
            atr_approx = max(bars[-1].high-bars[-1].low,spec.point*25) if bars else spec.point*50
            spread_atr = round(tick.spread_points*spec.point/atr_approx*100,1) if tick else 0.
            radar.append(dict(symbol=sym,digits=spec.digits,point=spec.point,
                bid=tick.bid if tick else 0,ask=tick.ask if tick else 0,spread_points=tick.spread_points if tick else 0,
                spread_atr_pct=min(99.,spread_atr),regime=self.regimes[sym].value,readiness=self.readiness[sym],
                ichi_m15=cached[1],
                buy_pressure=self.buy_pressure[sym],shield=self.shield_status[sym],bars=[b.model_dump() for b in bars[-110:]]))
        positions = []
        books = {}
        for name in ("RAW","ML"):
            ledger = self.paper_books[name]
            rows = []
            for p in ledger.positions.values():
                tick = self.ticks.get(p.symbol)
                price = (tick.bid if p.side=="BUY" else tick.ask) if tick else p.entry_price
                rows.append({**asdict(p),"book":name,"label":"Raw Only" if name=="RAW" else "Raw + ML",
                             "current_price":price,"profit":self._paper_pnl(p,price)})
            positions.extend(rows)
            books[name] = dict(label="Raw Only" if name=="RAW" else "Raw + ML",equity=ledger.equity,
                start_equity=self.config.paper.start_equity,positions=rows,trades=ledger.trades,wins=ledger.wins,
                net_pnl=ledger.equity-self.config.paper.start_equity,
                profit_factor=ledger.gross_win/ledger.gross_loss if ledger.gross_loss else (999. if ledger.gross_win else 0.),
                pnl_r=ledger.pnl_r,model_id=None if name=="RAW" else
                    self.model_id if self.ml_labeler.trained else self.candidate_id or None)
        return dict(version=self.config.app.version,server_time_ms=now,trading_mode=self.config.app.trading_mode.value,
            model_id=self.model_id,paused=self.risk.paused,killed=self.risk.killed,bridge_connected=stale<10,
            bridge_stale_sec=round(stale,1),bridge_latency_ms=self.bridge_latency_ms,ticks_per_sec=self.ticks_per_sec,
            scans_count=self.scans_count,active_thought=self.active_thought,account=self.account.model_dump(),
            shadow_equity=self.paper_equity,radar=radar,positions=[p.model_dump() for p in self.open_positions],
            decisions=[e.model_dump() for e in self.recent_decisions],
            manual_shield_override=self.shields.manual_shock_override,kill_reason=self.kill_state.reason,
            live_trading_enabled=self.env.allow_live_trading,entry_block_reason=self.entry_block_reason(),
            ml={**self.ml_labeler.diagnostics(),"role":"CHAMPION" if self.model_selection.get("execution_approved") else
                "CANDIDATE" if self.challenger_labeler.trained else "EMPTY","challenger_id":self.candidate_id,"calibration":self.calibration_status},
            hard_guard=self.hard_guard.model_dump(),
            paper={"equity":self.paper_equity,"positions":positions,"books":books,"run_id":self.paper_run_id,"start_equity":self.config.paper.start_equity})

    async def broadcast_state(self):
        for ws in list(self.ws_clients):
            try:
                await asyncio.wait_for(ws.send_json(self.get_live_state_snapshot()),timeout=.1)
            except Exception:
                self.ws_clients.discard(ws)

    async def stop_background_tasks(self):
        await self._save_runtime()

    async def _learn_broker_costs(self, new_trades: list[TradeRecord] | None = None) -> None:
        """Commission per lot and slippage per symbol, from the last closed MT5 trades.

        MT5 reports the entry deal's commission; the exit side usually costs the same, so the
        round trip is taken as twice the entry commission."""
        trades = await self.db.list_trades(limit=2000, execution_origins=["MT5_DEMO","MT5_REAL"])
        if new_trades:
            seen = {t.trade_id for t in trades}
            trades += [t for t in new_trades if t.trade_id not in seen and t.execution_origin in ("MT5_DEMO","MT5_REAL")]
        by_sym: dict[str, list[TradeRecord]] = {}
        for t in sorted(trades, key=lambda t: t.close_time):
            if t.volume > 0:
                by_sym.setdefault(t.symbol, []).append(t)
        out: dict[str, dict[str, float]] = {}
        for sym, ts in by_sym.items():
            last = ts[-30:]
            comm = sorted(abs(t.commission) * 2 / t.volume for t in last)
            slip = sorted(abs(t.slippage_points) for t in last)
            out[sym] = {
                "commission_per_lot": round(comm[len(comm) // 2], 2),
                "slippage_points": round(slip[len(slip) // 2], 1),
                "trades": float(len(last)),
            }
        self.learned_costs = out

    def filters_view(self) -> dict[str, Any]:
        f = self.config.filters
        self.filter_learner.min_samples = f.min_samples
        now_ts = int(utc_now_ms() // 1000)
        upcoming = []
        for ev in self.shields.news_events():
            try:
                ts = int(datetime.fromisoformat(str(ev["timestamp_utc"]).replace("Z", "+00:00")).timestamp())
            except (KeyError, ValueError):
                continue
            if -3600 <= ts - now_ts <= 36 * 3600:
                upcoming.append({"title": ev.get("title", ""), "time_utc": ts})
        upcoming.sort(key=lambda e: e["time_utc"])
        return {
            "settings": f.model_dump(),
            "news": {
                "enabled": self.config.shields.news_blackout_enabled,
                "buffer_minutes": self.config.shields.news_buffer_minutes,
                "from_mt5": bool(self.shields.live_news_updated_ts),
                "mt5_updated_ts": self.shields.live_news_updated_ts,
                "upcoming": upcoming[:12],
            },
            "htf": {tf: self.filter_learner.table(f"htf:{tf}", HTF_BUCKETS) for tf in ("M15", "H1", "BOTH")},
            "session": self.filter_learner.table("session", SESSIONS),
            "ichimoku": self.filter_learner.table(f"ichi:{f.ichimoku_threshold}", ICHI_BUCKETS),
            "server_offset_sec": self.server_offset_sec,
        }
