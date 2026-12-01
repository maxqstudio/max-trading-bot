from test_bot_runtime import runtime
from backend.bridge.simulator import SimulatedMT5Bridge
from backend.core.models import TickSnapshot


def test_radar_preserves_v2_spread_indicator_and_full_buffer_ichimoku(runtime,monkeypatch):
    orch,_=runtime
    bars=SimulatedMT5Bridge(symbols=['XAUUSD'],seed=42).generate_bootstrap_bars(count=2000)['XAUUSD']
    orch.bars['XAUUSD'].extend(bars)
    orch.ticks['XAUUSD']=TickSnapshot(symbol='XAUUSD',bid=2600,ask=2600.2,spread_points=20)
    observed=[]
    def score(source,timeframe):
        observed.append((len(source),timeframe))
        return 3
    monkeypatch.setattr('backend.engine.orchestrator.htf_score',score)
    row=orch.get_live_state_snapshot()['radar'][0]
    assert row['ichi_m15']==3
    assert observed==[(2000,15)]
    point=orch.specs['XAUUSD'].point
    expected=min(99.,round(20*point/max(bars[-1].high-bars[-1].low,point*25)*100,1))
    assert row['spread_atr_pct']==expected and expected>0
    assert len(row['bars'])==110
