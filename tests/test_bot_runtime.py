import asyncio
import pytest
from fastapi.testclient import TestClient
from backend.core.config import API_PORT, BOT_ID, MAGIC, EnvSettings, load_trading_config
from backend.core.models import AccountState, BridgeSyncRequest, TradingMode
from backend.engine.orchestrator import TradingOrchestrator
from backend.api.routes import create_app
from backend.storage.database import Database

BRIDGE = "bot-bridge-test-secret-1234567890"
CONTROL = "bot-control-test-secret-1234567890"


@pytest.fixture
def runtime(tmp_path):
    cfg = load_trading_config(local_path=None)
    cfg.app.database_path = str(tmp_path/"bot.db")
    cfg.app.kill_switch_path = str(tmp_path/"kill.json")
    cfg.app.snapshots_dir = str(tmp_path/"models")
    db = Database(cfg.app.database_path)
    asyncio.run(db.connect())
    orch = TradingOrchestrator(cfg,EnvSettings(_env_file=None,bridge_auth_token=BRIDGE,control_api_token=CONTROL),db)
    asyncio.run(orch.initialize_from_storage())
    yield orch,TestClient(create_app(orch),headers={"X-Control-Token":CONTROL})
    asyncio.run(db.close())


def test_isolated_safe_defaults():
    cfg = load_trading_config(local_path=None)
    assert cfg.app.port==API_PORT==8766
    assert cfg.instruments.magic_number==MAGIC!=202602
    assert cfg.app.trading_mode==TradingMode.SHADOW_ONLY
    assert cfg.app.database_path=="data/bot/trading.db"
    assert not EnvSettings(_env_file=None).allow_live_trading
    assert not hasattr(cfg,"ai") and not hasattr(cfg,"supervisor")


def test_bot_environment_loads_its_numeric_port_and_refuses_v2_port(tmp_path):
    path = tmp_path/".env.bot"
    path.write_text("MAXBOT_API_PORT=8766\n",encoding="utf-8")
    assert EnvSettings(_env_file=path).api_port==8766
    path.write_text("MAXBOT_API_PORT=8765\n",encoding="utf-8")
    with pytest.raises(ValueError):
        EnvSettings(_env_file=path)


def test_auth_and_v2_bridge_rejected_before_mutation(runtime):
    orch,client = runtime
    assert client.get("/api/health").status_code==200
    assert TestClient(create_app(orch)).get("/api/state").status_code==401
    req = BridgeSyncRequest(account=AccountState()).model_dump(mode="json")
    result = client.post("/api/bridge/sync",json=req,headers={"X-Bridge-Token":BRIDGE})
    assert result.status_code==409
    assert orch.last_bridge_sync_ms==0


def test_no_model_blocks_entries_and_kill_survives_restart(runtime):
    orch,client = runtime
    orch.config.app.trading_mode = TradingMode.MT5_DEMO
    assert orch.entry_block_reason()=="ML_MODEL_NOT_READY"
    assert client.post("/api/control/kill",json={"mode":"FLATTEN_KILL","confirm_code":"KILL"}).status_code==200
    assert orch.risk.killed
    other = TradingOrchestrator(orch.config,orch.env,orch.db)
    assert other.risk.killed


def test_legacy_endpoints_are_gone(runtime):
    _,client = runtime
    for endpoint in ("/api/evolution","/api/setup/llm","/api/setup/supervisor","/api/brain"):
        assert client.get(endpoint).status_code==404


def test_duplicate_or_historical_bars_never_scan(runtime):
    from backend.bridge.simulator import SimulatedMT5Bridge
    orch,_ = runtime
    sim = SimulatedMT5Bridge(symbols=["XAUUSD"],seed=42)
    req = sim.step_and_build_sync(close_bar_every=1)
    req.history_bars = sim.generate_bootstrap_bars(count=200)["XAUUSD"]
    req.closed_bars = []
    asyncio.run(orch.handle_bridge_sync(req))
    assert orch.scans_count==0
    req.closed_bars = [orch.bars["XAUUSD"][-1]]
    asyncio.run(orch.handle_bridge_sync(req))
    assert orch.scans_count==0


def test_empty_model_still_opens_deterministic_paper_and_saves_training_features(runtime,monkeypatch):
    from types import SimpleNamespace
    from backend.core.models import Bar, MarketRegime, Side, TickSnapshot, TradeSignal, utc_now_ms
    from backend.engine.signals import Candidate, FEATURE_NAMES
    orch,_ = runtime
    now = utc_now_ms()//1000
    bar = Bar(symbol="XAUUSD",timestamp=now-60,open=2650,high=2651,low=2649,close=2650)
    orch.bars["XAUUSD"].append(bar)
    orch.ticks["XAUUSD"] = TickSnapshot(symbol="XAUUSD",bid=2650,ask=2650.1,spread_points=10)
    signal = TradeSignal(symbol="XAUUSD",strategy_id="liquidity_sweep",side=Side.BUY,
        entry_price=2650.1,sl_price=2645,tp_price=2660,atr=3,confidence=.7,regime=MarketRegime.RANGING)
    candidate = Candidate(signal,SimpleNamespace(regime=MarketRegime.RANGING),[.1]*len(FEATURE_NAMES))
    monkeypatch.setattr("backend.engine.orchestrator.select_candidate",lambda *a,**kw:(candidate,"SETUP"))
    monkeypatch.setattr("backend.engine.orchestrator.classify_regime",lambda *a,**kw:
        SimpleNamespace(regime=MarketRegime.RANGING,indicators=SimpleNamespace(adx14=20,atr14=3)))
    orch.shields.config.rollover_blackout_enabled=False
    orch.shields.config.friday_flatten_enabled=False
    orch.shields.config.news_blackout_enabled=False
    asyncio.run(orch._evaluate_symbol_on_bar_close(bar,now))
    assert "XAUUSD" in orch.paper_positions
    assert not orch.ml_labeler.trained
    assert orch.paper_positions["XAUUSD"].ml_confidence is None
    tick = TickSnapshot(symbol="XAUUSD",bid=2661,ask=2661.1,spread_points=10)
    asyncio.run(orch._update_paper_position(tick,now+60))
    trades = asyncio.run(orch.db.list_trades())
    assert len(trades)==1 and len(trades[0].entry_features)==len(FEATURE_NAMES)
    assert trades[0].scored_model_id==""
    assert trades[0].execution_origin=="PAPER"
