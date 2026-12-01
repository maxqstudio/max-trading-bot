import asyncio

from backend.core.models import Bar
from backend.ml.replay import ReplayStore, replay_raw, history_readiness
from backend.core.config import load_trading_config
from backend.risk.manager import DEFAULT_SPECS
from test_bot_runtime import runtime


def bars(count=610, start=100000):
    return [Bar(symbol="XAUUSD",timestamp=start+i*60,open=2600,high=2601,low=2599,
                close=2600,volume=100,spread_points=20) for i in range(count)]


def test_replay_requires_history_and_does_not_claim_sparse_data_is_ready():
    assert not history_readiness([], 3000000, 0)["ready"]
    assert not history_readiness(bars(2), 3000000, 0)["ready"]


def test_replay_only_feeds_closed_prefixes_and_keeps_live_configuration_intact(tmp_path, monkeypatch):
    from backend.engine.orchestrator import TradingOrchestrator
    source=bars()
    cfg=load_trading_config(local_path=None)
    before=cfg.model_dump()
    seen=[]
    async def evaluate(self,bar,now):
        assert all(b.timestamp<=bar.timestamp for b in self.bars['XAUUSD'])
        assert now==bar.timestamp+60
        assert self.config.app.trading_mode=='SHADOW_ONLY'
        assert not self.ml_labeler.trained
        seen.append(bar.timestamp)
    monkeypatch.setattr(TradingOrchestrator,'_evaluate_symbol_on_bar_close',evaluate)
    result=asyncio.run(replay_raw(source,cfg,DEFAULT_SPECS['XAUUSD'],0,
        source[600].timestamp,source[-1].timestamp+60,{}))
    assert seen==[b.timestamp for b in source[600:]]
    assert cfg.model_dump()==before
    assert result['source']=='DETERMINISTIC_RAW_REPLAY'
    assert result['samples']==[]


def test_replay_store_never_labels_history_as_prospective_paper():
    from test_paper_calibration import trade
    from types import SimpleNamespace
    from backend.core.config import config_fingerprint
    cfg=load_trading_config(local_path=None)
    store=ReplayStore()
    record=trade(SimpleNamespace(config=cfg),1,model='',probability=None)
    asyncio.run(store.save_trade(record))
    assert store.trades[0].execution_origin=='BACKTEST'
    assert store.trades[0].paper_book=='RAW'


def test_ambiguous_bar_hits_adverse_exit_first_and_unclosed_positions_are_excluded(monkeypatch):
    from backend.engine.orchestrator import TradingOrchestrator, PaperPosition
    cfg=load_trading_config(local_path=None)
    source=bars(602)
    source[-1]=source[-1].model_copy(update={'high':2604,'low':2596})
    async def enter(self,bar,now):
        if not self.paper_positions:
            self.paper_positions['XAUUSD']=PaperPosition(symbol='XAUUSD',strategy_id='tick_imbalance',
                regime='RANGING',side='SELL',entry_price=2600,sl=2602,tp=2598,risk_dist=2,
                volume=.1,open_time=now,ml_confidence=None,version_id='RULES',spread_points=20,
                entry_features=[.1],paper_run_id='replay')
    monkeypatch.setattr(TradingOrchestrator,'_evaluate_symbol_on_bar_close',enter)
    result=asyncio.run(replay_raw(source,cfg,DEFAULT_SPECS['XAUUSD'],0,
        source[600].timestamp,source[-1].timestamp+60,{'slippage_points':0,'commission_per_lot':0}))
    assert result['trades']==1
    assert result['samples'][0]['pnl_r']<0
    assert result['open_positions_excluded']==1
    # Bars beyond the requested cutoff cannot change the sample set.
    repeated=asyncio.run(replay_raw(source+bars(5,source[-1].timestamp+60),cfg,DEFAULT_SPECS['XAUUSD'],0,
        source[600].timestamp,source[-1].timestamp+60,{'slippage_points':0,'commission_per_lot':0}))
    assert result['samples']==repeated['samples']


def test_calibration_consumes_replay_without_writing_forward_trades(runtime,monkeypatch):
    from backend.ml.filter import Sample
    from backend.engine.signals import FEATURE_NAMES
    orch,_=runtime
    samples=[Sample([.1]*len(FEATURE_NAMES),100,200,-1)]
    received=[]
    async def prepare():
        return samples,{'source':'DETERMINISTIC_RAW_REPLAY'}
    def train(actual,*args):
        received.extend(actual)
        assert args[-1]['source']=='DETERMINISTIC_RAW_REPLAY'
        return {'status':'HOLD','reason':'Insufficient evidence'}
    monkeypatch.setattr(orch,'prepare_raw_replay',prepare)
    monkeypatch.setattr('backend.ml.training.train_candidate',train)
    before=orch.paper_run_id
    asyncio.run(orch.calibrate_from_paper(force=True))
    assert received==samples
    assert asyncio.run(orch.db.list_trades())==[]
    assert orch.paper_run_id==before and not orch.paper_positions


def test_historical_tick_is_fresh_against_replay_clock(monkeypatch):
    seen=[]
    def scan(*args):
        seen.append(args[2][-1].timestamp)
        return None,'NO_SETUP'
    monkeypatch.setattr('backend.engine.orchestrator.select_candidate',scan)
    cfg=load_trading_config(local_path=None)
    source=bars(602)
    asyncio.run(replay_raw(source,cfg,DEFAULT_SPECS['XAUUSD'],0,
        source[600].timestamp,source[-1].timestamp+60,{}))
    assert seen==[b.timestamp for b in source[600:]]


def test_forward_raw_replaces_overlapping_replay_labels(runtime,monkeypatch):
    from test_paper_calibration import trade
    from backend.ml.filter import Sample
    from backend.engine.signals import FEATURE_NAMES
    orch,_=runtime
    record=trade(orch,1,model='',probability=None)
    asyncio.run(orch.db.save_trade(record))
    first=record.open_time
    historical=[Sample([.1]*len(FEATURE_NAMES),first-300,first-100,-1),
                Sample([.1]*len(FEATURE_NAMES),first-10,first+10,1)]
    async def prepare():
        return historical,{'source':'DETERMINISTIC_RAW_REPLAY'}
    received=[]
    def train(samples,*args):
        received.extend(samples)
        assert args[-1]['paper_samples']==1
        assert args[-1]['replay_samples']==1
        return {'status':'HOLD','reason':'test evidence'}
    monkeypatch.setattr(orch,'prepare_raw_replay',prepare)
    monkeypatch.setattr('backend.ml.training.train_candidate',train)
    asyncio.run(orch.calibrate_from_paper(force=True))
    assert len(received)==2
    assert historical[0] in received and historical[1] not in received
    assert received[-1].start==record.open_time


def test_replay_cache_reuses_frozen_input_and_invalidates_after_capital_change(runtime,monkeypatch):
    from backend.core.models import utc_now_ms
    from backend.core.config import config_fingerprint
    orch,_=runtime
    now=utc_now_ms()//1000//60*60
    source=bars(35*24*4,now-35*86400)
    # Keep the fixture small while spanning the complete rolling time range.
    source=[b.model_copy(update={'timestamp':now-35*86400+i*900}) for i,b in enumerate(source)]
    source.append(source[-1].model_copy(update={'timestamp':now-60}))
    async def load(*args):
        return source
    calls=[]
    def run(bars,cfg,spec,offset,cutoff,as_of,costs,**kw):
        calls.append(cfg.paper.start_equity)
        return {'source':'DETERMINISTIC_RAW_REPLAY','samples':[],'trades':0,
            'through':as_of,'cutoff':cutoff,'capital':cfg.paper.start_equity,
            'config_fingerprint':config_fingerprint(cfg),'open_positions_excluded':0}
    monkeypatch.setattr(orch.db,'load_bar_window',load)
    monkeypatch.setattr('backend.ml.replay.run_replay',run)
    monkeypatch.setattr('backend.engine.orchestrator.utc_now_ms',lambda:now*1000)
    async def check():
        await orch.prepare_raw_replay()
        await orch.prepare_raw_replay()
        assert calls==[10000]
        orch.config.paper.start_equity=100
        await orch.prepare_raw_replay()
        assert calls==[10000,100]
        assert await orch.db.list_trades()==[]
    asyncio.run(check())
