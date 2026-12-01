import asyncio
from types import SimpleNamespace

from test_bot_runtime import runtime
from backend.core.config import config_fingerprint,load_trading_config
from backend.core.models import Bar,Side,TickSnapshot,TradeSignal,utc_now_ms
from backend.engine.signals import Candidate,FEATURE_NAMES


def setup_signal(orch,monkeypatch,probability=None):
    now = utc_now_ms()//1000
    bar = Bar(symbol="XAUUSD",timestamp=now-60,open=2650,high=2651,low=2649,close=2650)
    orch.bars["XAUUSD"].append(bar)
    orch.ticks["XAUUSD"] = TickSnapshot(symbol="XAUUSD",bid=2650,ask=2650.1,spread_points=10)
    signal = TradeSignal(symbol="XAUUSD",strategy_id="liquidity_sweep",side=Side.BUY,
        entry_price=2650.1,sl_price=2645,tp_price=2660,atr=3,confidence=.7,regime="RANGING")
    from backend.core.models import MarketRegime
    assessment = SimpleNamespace(regime=MarketRegime.RANGING,indicators=SimpleNamespace(adx14=20,atr14=3))
    candidate = Candidate(signal,assessment,[.1]*len(FEATURE_NAMES))
    monkeypatch.setattr("backend.engine.orchestrator.select_candidate",lambda *a,**kw:(candidate,"SETUP"))
    monkeypatch.setattr("backend.engine.orchestrator.classify_regime",lambda *a,**kw:assessment)
    orch.shields.config.rollover_blackout_enabled=False
    orch.shields.config.friday_flatten_enabled=False
    orch.shields.config.news_blackout_enabled=False
    if probability is not None:
        orch.challenger_labeler = SimpleNamespace(trained=True,
            metadata={"model_id":"CB-0000000000000001","offline_passed":True,
                      "config_fingerprint":config_fingerprint(orch.config),"trained_through":now-1000},
            predict=lambda features:probability)
        orch.model_selection.update(challenger_id=orch.candidate_id,loaded_at=now-1)
    return bar,now


def test_gold_only_and_original_promotion_thresholds():
    cfg = load_trading_config(local_path=None)
    assert cfg.instruments.symbols==["XAUUSD"]
    assert cfg.ml.lookback_days==28 and cfg.ml.training_interval_minutes==1440
    assert (cfg.ml.min_test_trades,cfg.ml.min_profit_factor,cfg.ml.oos_max_drawdown_pct)==(20,1.2,3.)
    assert (cfg.ml.forward_min_trades,cfg.ml.shadow_min_profit_factor)==(15,1.15)
    assert (cfg.ml.monte_carlo_iterations,cfg.ml.monte_carlo_p95_max_dd_pct,cfg.ml.monte_carlo_max_ruin_probability)==(1000,4.5,.01)
    assert cfg.ml.rollback_live_dd_pct==1.5


def test_raw_and_ml_have_separate_positions_results_and_training_source(runtime,monkeypatch):
    orch,_ = runtime
    bar,now = setup_signal(orch,monkeypatch,.9)
    captured = []
    def train(samples,*args):
        captured.extend(samples)
        return {"status":"HOLD","reason":"snapshot test"}
    monkeypatch.setattr("backend.ml.training.train_candidate",train)
    async def run():
        await orch._evaluate_symbol_on_bar_close(bar,now)
        assert len(orch.paper_books["RAW"].positions)==len(orch.paper_books["ML"].positions)==1
        assert orch.paper_books["RAW"].positions["XAUUSD"].ml_confidence is None
        await orch._update_paper_position(TickSnapshot(symbol="XAUUSD",bid=2661,ask=2661.1,spread_points=10),now+60)
        trades = await orch.db.list_trades()
        assert {t.paper_book for t in trades}=={"RAW","ML"}
        assert orch.paper_books["RAW"].equity==orch.paper_books["ML"].equity
        await orch.calibrate_from_paper(force=True)
        assert len(captured)==1
        assert any(d.tag=="ML ACCEPT" for d in orch.recent_decisions)
    asyncio.run(run())


def test_ml_rejection_does_not_change_raw_entry(runtime,monkeypatch):
    orch,_ = runtime
    bar,now = setup_signal(orch,monkeypatch,.1)
    asyncio.run(orch._evaluate_symbol_on_bar_close(bar,now))
    assert "XAUUSD" in orch.paper_books["RAW"].positions
    assert not orch.paper_books["ML"].positions
    assert any(d.tag=="ML REJECT" for d in orch.recent_decisions)


def test_setting_100_capital_restarts_both_books_without_erasing_raw_history(runtime,monkeypatch):
    orch,client = runtime
    monkeypatch.setattr("backend.core.config.save_local_config",lambda *a,**kw:None)
    old_run = orch.paper_run_id
    from test_paper_calibration import trade
    asyncio.run(orch.db.save_trade(trade(orch,0,model="",probability=None)))
    fingerprint = config_fingerprint(orch.config)
    result = client.put("/api/setup/paper-capital",json={"capital":100})
    assert result.status_code==200
    assert orch.config.paper.start_equity==100
    assert orch.paper_books["RAW"].equity==orch.paper_books["ML"].equity==100
    assert orch.paper_run_id!=old_run
    assert config_fingerprint(orch.config)==fingerprint
    assert len(asyncio.run(orch.db.list_trades(execution_origins=["PAPER"],paper_book="RAW")))==1
    assert client.get("/api/setup").json()["paper_start_equity"]==100
    assert client.put("/api/setup/paper-capital",json={"capital":0}).status_code==422


def test_100_capital_keeps_the_existing_broker_lot_and_risk_limits(runtime,monkeypatch):
    orch,_ = runtime
    monkeypatch.setattr("backend.core.config.save_local_config",lambda *a,**kw:None)
    asyncio.run(orch.reset_paper_capital(100))
    bar,now = setup_signal(orch,monkeypatch)
    asyncio.run(orch._evaluate_symbol_on_bar_close(bar,now))
    assert not orch.paper_positions
    assert any(d.tag in ("LOT_TOO_SMALL","ACTUAL_RISK_BUDGET") for d in orch.recent_decisions)
