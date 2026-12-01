from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.core.config import config_fingerprint
from backend.engine.signals import FEATURE_NAMES
from backend.ml.filter import CatBoostFilter, Sample, purged_split
from backend.ml.gates import oos_gate, stress_metrics


def metrics(pnl, risk_pct=.5):
    values = np.asarray(pnl,dtype=float)
    wins = float(values[values>0].sum())
    loss = float(-values[values<0].sum())
    equity = peak = 10000.
    dd = 0.
    for r in values:
        equity *= 1+r*risk_pct/100
        peak = max(peak,equity)
        dd = max(dd,(peak-equity)/peak*100)
    std = float(values.std()) if len(values) else 0.
    mean = float(values.mean()) if len(values) else 0.
    return dict(trades=len(values),net_r=float(values.sum()),expectancy_r=mean,
                sharpe_ratio=mean/std*np.sqrt(min(len(values),252)) if std>1e-9 else 0.,
                profit_factor=wins/loss if loss else (999. if wins else 0.),max_drawdown_pct=dd)


def training_readiness(samples, config):
    required = config.ml.min_train_samples * 3
    starts = len({s.start for s in samples})
    enough = len(samples) >= required and starts >= 100
    return dict(can_train=enough, samples=len(samples), required_samples=required,
        independent_entries=starts, required_independent_entries=100,
        reason=("Ready for temporal validation and training; all existing gates still apply" if enough else
            f"Waiting for closed Raw Only trades: {len(samples)}/{required} minimum samples, "
            f"{starts}/100 independent entry times. Historical candles are not training trades."))


def train_candidate(samples:list[Sample],config,output:Path,champion=None,dataset_metadata=None):
    samples = sorted(samples,key=lambda s:(s.start,s.end,s.features))
    if any(s.end<s.start or not np.isfinite(s.features).all() or not np.isfinite(s.pnl_r) for s in samples):
        raise ValueError("Invalid training sample")
    if any(len(s.features)!=len(FEATURE_NAMES) for s in samples):
        raise ValueError("Training feature schema mismatch")
    cfg = config.ml
    times = sorted({s.start for s in samples})
    if not training_readiness(samples, config)["can_train"]:
        return {"status":"HOLD","reason":"Insufficient independent chronological samples","samples":len(samples)}
    edges = [times[int(len(times)*fraction)] for fraction in (.4,.6,.8)] + [max(s.end for s in samples)+1]
    report = []
    final_model = None
    for start,stop in zip(edges,edges[1:]):
        preceding,test = purged_split(samples,start,stop,cfg.embargo_sec)
        if len(preceding)<cfg.min_train_samples or len(test)<cfg.min_test_trades:
            return {"status":"HOLD","reason":"Insufficient samples after temporal purging"}
        preceding_times = sorted({s.start for s in preceding})
        val_start = preceding_times[int(len(preceding_times)*.6)]
        calibration_start = preceding_times[int(len(preceding_times)*.8)]
        train,validation = purged_split(preceding,val_start,start,cfg.embargo_sec)
        validation = [s for s in validation if s.end+cfg.embargo_sec<calibration_start]
        calibration_data = [s for s in preceding if s.start>=calibration_start]
        if len(train)<cfg.min_train_samples or len(validation)<50:
            return {"status":"HOLD","reason":"Insufficient fit/early-stopping validation samples"}
        x = np.asarray([s.features for s in train]); y = np.asarray([int(s.pnl_r>0) for s in train])
        xv = np.asarray([s.features for s in validation]); yv = np.asarray([int(s.pnl_r>0) for s in validation])
        xt = np.asarray([s.features for s in test]); yt = np.asarray([int(s.pnl_r>0) for s in test])
        xc = np.asarray([s.features for s in calibration_data]); yc = np.asarray([int(s.pnl_r>0) for s in calibration_data])
        if len(calibration_data)<50 or any(len(np.unique(labels))<2 for labels in (y,yv,yc,yt)):
            return {"status":"HOLD","reason":"Both outcome classes required in every temporal partition"}
        model = CatBoostClassifier(iterations=400,depth=3,learning_rate=.03,l2_leaf_reg=20,
            random_seed=42,task_type="CPU",thread_count=1,has_time=True,boosting_type="Ordered",
            loss_function="Logloss",eval_metric="Logloss",verbose=False,allow_writing_files=False)
        model.fit(x,y,eval_set=(xv,yv),early_stopping_rounds=40,use_best_model=True)
        logistic = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=2000,random_state=42))
        logistic.fit(x,y)
        raw_calibration = np.clip(model.predict_proba(xc)[:,1],1e-8,1-1e-8)
        calibrator = LogisticRegression(C=.1,max_iter=2000,random_state=42)
        calibrator.fit(np.log(raw_calibration/(1-raw_calibration)).reshape(-1,1),yc)
        raw_prob = np.clip(model.predict_proba(xt)[:,1],1e-8,1-1e-8)
        prob = calibrator.predict_proba(np.log(raw_prob/(1-raw_prob)).reshape(-1,1))[:,1]
        baseline_prob = logistic.predict_proba(xt)[:,1]
        pnl = np.asarray([s.pnl_r for s in test])
        selected = metrics(pnl[prob>=cfg.min_probability],config.risk.risk_per_trade_pct)
        selected.update(stress_metrics(pnl[prob>=cfg.min_probability],config))
        raw = metrics(pnl,config.risk.risk_per_trade_pct)
        baseline = metrics(pnl[baseline_prob>=cfg.min_probability],config.risk.risk_per_trade_pct)
        brier = float(np.mean((prob-yt)**2))
        logistic_brier = float(np.mean((baseline_prob-yt)**2))
        prior_brier = float(np.mean((float(y.mean())-yt)**2))
        reason = oos_gate(selected,None if champion else raw,config)
        passed = reason is None and selected["net_r"]>baseline["net_r"] and brier<min(prior_brier,logistic_brier)
        report.append(dict(start=start,stop=stop,train_samples=len(train),validation_samples=len(validation),
            train_label_end=max(s.end for s in train),validation_start=val_start,
            validation_label_end=max(s.end for s in validation),calibration_start=calibration_start,
            calibration_label_end=max(s.end for s in calibration_data),test_start=start,
            catboost=selected,unfiltered=raw,logistic=baseline,brier=brier,logistic_brier=logistic_brier,
            prior_brier=prior_brier,passed=bool(passed),reason=reason or ("Calibration/baseline comparison failed" if not passed else "Passed existing OOS and Monte Carlo gates"),
            best_iteration=model.best_iteration_))
        final_model = model
    comparison = {"benchmark":"RAW","passed":all(r["passed"] for r in report)}
    if champion:
        fresh = np.asarray([s.start>champion.metadata["trained_through"] for s in test])
        champion_probs = np.asarray([champion.predict(s.features) for s in test])[fresh]
        fresh_prob,fresh_pnl,fresh_y = prob[fresh],pnl[fresh],yt[fresh]
        contender = metrics(fresh_pnl[fresh_prob>=cfg.min_probability],config.risk.risk_per_trade_pct)
        contender.update(stress_metrics(fresh_pnl[fresh_prob>=cfg.min_probability],config))
        incumbent = metrics(fresh_pnl[champion_probs>=cfg.min_probability],config.risk.risk_per_trade_pct)
        reason = oos_gate(contender,incumbent,config)
        gain = float(np.mean((champion_probs-fresh_y)**2)-np.mean((fresh_prob-fresh_y)**2)) if len(fresh_y) else 0.
        passed = reason is None and gain>=cfg.min_oos_brier_gain
        comparison = dict(benchmark=champion.metadata["model_id"],passed=bool(passed),candidate=contender,
                          champion=incumbent,brier_gain=gain,reason=reason)
        if not passed:
            report[-1]["passed"] = False
            report[-1]["reason"] = reason or "Insufficient OOS Brier improvement over champion"
    fingerprint = config_fingerprint(config)
    data_hash = hashlib.sha256(json.dumps([s.__dict__ for s in samples],sort_keys=True).encode()).hexdigest()
    model_id = "CB-"+hashlib.sha256((data_hash+fingerprint+version("catboost")).encode()).hexdigest()[:16]
    wrapper = CatBoostFilter()
    wrapper.model = final_model
    wrapper.metadata = dict(model_id=model_id,feature_names=FEATURE_NAMES,offline_passed=all(r["passed"] for r in report),
        config_fingerprint=fingerprint,dataset_sha256=data_hash,samples=len(samples),folds=report,
        comparison=comparison,
        trained_through=max(s.end for s in samples),catboost_version=version("catboost"),
        calibration={"coef":float(calibrator.coef_[0,0]),"intercept":float(calibrator.intercept_[0])},
        status="SHADOWING" if all(r["passed"] for r in report) else "REJECTED",
        final_window="Untouched by fitting, early stopping and hyperparameter tuning",
        dataset_source=(dataset_metadata or {}).get("source","CLOSED_DETERMINISTIC_PAPER"),
        dataset_metadata=dataset_metadata or {},
        limitations="Paper outcomes are not broker fills; prospective paper acceptance required before execution")
    wrapper.save(output/model_id)
    return wrapper.metadata
