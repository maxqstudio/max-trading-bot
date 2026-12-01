import asyncio
from pathlib import Path

import numpy as np
import pytest

from test_bot_runtime import runtime
from backend.core.config import config_fingerprint, load_trading_config
from backend.core.models import TradeRecord, utc_now_ms
from backend.engine.signals import FEATURE_NAMES
from backend.ml.filter import Sample
from backend.ml.training import train_candidate


def test_training_requires_sufficient_temporal_evidence(tmp_path):
    result = train_candidate([],load_trading_config(local_path=None),tmp_path)
    assert result["status"]=="HOLD"
    assert not list(tmp_path.glob("**/model.cbm"))


def test_real_catboost_fit_calibration_and_final_holdout_are_disjoint(tmp_path):
    rng = np.random.default_rng(42)
    samples = []
    for i in range(3600):
        x = rng.normal(size=len(FEATURE_NAMES))
        win = (x[0]>0)==(x[1]>0)
        samples.append(Sample(x.tolist(),100000+i*300,100120+i*300,1.6 if win else -1.1))
    report = train_candidate(samples,load_trading_config(local_path=None),tmp_path)
    assert len(report["folds"])==3
    for fold in report["folds"]:
        assert fold["train_label_end"]+300<fold["validation_start"]
        assert fold["validation_label_end"]+300<fold["calibration_start"]
        assert fold["calibration_label_end"]+300<fold["test_start"]
    assert isinstance(report["calibration"]["coef"],float)
    assert (tmp_path/report["model_id"]/"model.cbm").is_file()
    assert report["trained_through"]==max(s.end for s in samples)
    assert report["offline_passed"]==all(f["passed"] for f in report["folds"])


def trade(orch,i,*,origin="PAPER",model="CB-0000000000000001",probability=.9,pnl=10,fp=None):
    now = utc_now_ms()//1000
    return TradeRecord(trade_id=f"{origin}-{i}-{fp}",execution_origin=origin,
        version_id="RULES",symbol="XAUUSD",strategy_id="liquidity_sweep",regime="RANGING",side="BUY",
        volume=.1,entry_price=2650,exit_price=2651,sl_price=2645,tp_price=2660,
        open_time=now-100+i,close_time=now-99+i,pnl_money=pnl,pnl_r=pnl/50,
        scored_model_id=model,config_fingerprint=fp or config_fingerprint(orch.config),
        ml_confidence=probability,entry_features=[.1]*len(FEATURE_NAMES))


@pytest.mark.parametrize("scenario",["too_few","no_uplift","simulator","pass"])
def test_promotion_requires_new_model_specific_profitable_paper_evidence(runtime,scenario):
    orch,_ = runtime
    now = utc_now_ms()//1000
    orch.challenger_labeler.model = object()
    orch.challenger_labeler.metadata = dict(offline_passed=True,model_id="CB-0000000000000001",
        config_fingerprint=config_fingerprint(orch.config),trained_through=now-1000)
    orch.model_selection = dict(challenger_id=orch.candidate_id,loaded_at=now-200,execution_approved=False)
    async def run():
        n = 20 if scenario=="too_few" else 100
        for i in range(n):
            pnl = 10 if i%2==0 else -10
            origin = "SIMULATOR" if scenario=="simulator" else "PAPER"
            raw = trade(orch,i,origin=origin,model="",probability=None,pnl=pnl).model_copy(update={
                "trade_id":f"RAW-{i}","paper_book":"RAW","paper_run_id":orch.paper_run_id})
            await orch.db.save_trade(raw)
            if scenario=="no_uplift" or pnl>0:
                ml = trade(orch,i,origin=origin,probability=.9,pnl=pnl).model_copy(update={
                    "trade_id":f"ML-{i}","paper_book":"ML","paper_run_id":orch.paper_run_id})
                await orch.db.save_trade(ml)
        if scenario=="pass":
            result = await orch.approve_model()
            assert result["approved"] and orch.model_selection["execution_approved"]
        else:
            with pytest.raises(ValueError):
                await orch.approve_model()
            assert not orch.model_selection["execution_approved"]
    asyncio.run(run())


def test_calibration_uses_only_closed_paper_for_the_current_configuration(runtime,monkeypatch):
    orch,_ = runtime
    received = []
    def train(samples,*_):
        received.extend(samples)
        return {"status":"HOLD","reason":"test snapshot"}
    monkeypatch.setattr("backend.ml.training.train_candidate",train)
    async def run():
        for i in range(20):
            await orch.db.save_trade(trade(orch,i,model="",probability=None))
            await orch.db.save_trade(trade(orch,i,origin="SIMULATOR",model="",probability=None))
            await orch.db.save_trade(trade(orch,i,fp="different-strategy-config",model="",probability=None))
            await orch.db.save_trade(trade(orch,i,model="",probability=None).model_copy(update={
                "trade_id":f"ML-EXCLUDED-{i}","paper_book":"ML"}))
            old = utc_now_ms()//1000-29*86400
            await orch.db.save_trade(trade(orch,i,model="",probability=None).model_copy(update={
                "trade_id":f"OLD-RAW-{i}","open_time":old,"close_time":old+60}))
        result = await orch.calibrate_from_paper()
        assert result["paper_trades"]==20
        assert len(received)==20
        assert not orch.ml_labeler.trained
    asyncio.run(run())


@pytest.mark.parametrize("has_champion,should_pass",[(False,False),(True,True)])
def test_forward_comparison_uses_raw_initially_then_the_current_champion(runtime,has_champion,should_pass):
    orch,_ = runtime
    now = utc_now_ms()//1000
    cid = "CB-0000000000000001"
    champ = "CB-0000000000000002"
    if has_champion:
        orch.ml_labeler.model = object()
        orch.ml_labeler.metadata = dict(offline_passed=True,model_id=champ,
            config_fingerprint=config_fingerprint(orch.config),trained_through=now-2000)
    orch.challenger_labeler.model = object()
    orch.challenger_labeler.metadata = dict(offline_passed=True,model_id=cid,
        config_fingerprint=config_fingerprint(orch.config),trained_through=now-1000,
        comparison={"benchmark":champ if has_champion else "RAW"})
    orch.model_selection = dict(champion_id=champ if has_champion else None,challenger_id=cid,
                               loaded_at=now-200,execution_approved=has_champion)
    async def run():
        for i in range(15):
            baseline = trade(orch,i,pnl=5 if has_champion else 20,model=champ if has_champion else "").model_copy(update={
                "trade_id":f"BASE-{i}","paper_book":"ML" if has_champion else "RAW","paper_run_id":orch.paper_run_id})
            candidate = trade(orch,i,pnl=10,model=cid).model_copy(update={
                "trade_id":f"CAND-{i}","paper_book":"CHALLENGER" if has_champion else "ML","paper_run_id":orch.paper_run_id})
            await orch.db.save_trade(baseline)
            await orch.db.save_trade(candidate)
        if should_pass:
            await orch.approve_model()
            assert orch.model_id==cid
            assert orch.model_selection["history"][-1]["model_id"]==champ
        else:
            with pytest.raises(ValueError,match="deterministic"):
                await orch.approve_model()
            assert not orch.ml_labeler.trained
        assert orch.config.app.version=="1.0.0"
    asyncio.run(run())


def test_failed_daily_training_never_replaces_the_champion(runtime,monkeypatch):
    orch,_ = runtime
    now = utc_now_ms()//1000
    champ = "CB-0000000000000002"
    orch.ml_labeler.model = object()
    orch.ml_labeler.metadata = dict(offline_passed=True,model_id=champ,
        config_fingerprint=config_fingerprint(orch.config),trained_through=now-2000)
    orch.model_selection = {"champion_id":champ,"execution_approved":True}
    def train(samples,config,output,champion):
        assert champion is orch.ml_labeler
        return {"offline_passed":False,"status":"REJECTED","reason":"Did not beat champion"}
    monkeypatch.setattr("backend.ml.training.train_candidate",train)
    asyncio.run(orch.db.save_trade(trade(orch,1,model="",probability=None)))
    result = asyncio.run(orch.calibrate_from_paper(force=True))
    assert result["status"]=="REJECTED"
    assert orch.model_id==champ and orch.model_selection["champion_id"]==champ
    assert not orch.challenger_labeler.trained
    assert any(d.tag=="ML CANDIDATE_REJECTED" for d in orch.recent_decisions)


def test_existing_rollback_threshold_restores_the_deterministic_baseline(runtime):
    orch,_ = runtime
    orch.ml_labeler.model = object()
    orch.ml_labeler.metadata = {"offline_passed":True,"model_id":"CB-0000000000000001"}
    orch.model_selection = {"history":[{"model_id":None}],"peak_equity":100.,"execution_approved":True}
    asyncio.run(orch._check_ml_rollback(98.))
    assert not orch.ml_labeler.trained
    assert not orch.model_selection["execution_approved"]
    assert any(d.tag=="ML AUTO_ROLLBACK" for d in orch.recent_decisions)
