from __future__ import annotations

import math
from dataclasses import dataclass, field
from backend.core.models import Side
from backend.features.regime import classify_regime
from backend.features.htf import htf_bias, session_of
from backend.features.daylevels import prev_day_range
from backend.features.ichimoku import htf_score
from backend.strategies.registry import STRATEGY_CLASSES

FEATURE_NAMES = [f"strategy_{s}" for s in STRATEGY_CLASSES] + [
    "side", "confidence", "adx", "rsi", "volatility", "body_atr", "wick", "spread_atr",
    "ema_slope", "relative_volume", "hour_sin", "hour_cos", "m5_alignment", "m15_alignment", "h1_alignment"]


@dataclass
class Candidate:
    signal: object
    assessment: object
    features: list[float]
    context: dict = field(default_factory=dict)


def select_candidate(suite, config, bars, spec, spread_points, server_offset_sec=0):
    assessment = classify_regime(bars[-600:])
    if assessment is None:
        return None, "INDICATOR_WARMUP"
    m5, m15, h1 = (htf_bias(bars, n) for n in (5,15,60))
    previous = prev_day_range(bars)
    signals = suite.scan_all(spec.symbol,bars[-600:],assessment.indicators,assessment.regime,
        context={"prev_day":previous,"htf_m15":m15,"htf_h1":h1})
    if not signals:
        return None, "NO_SETUP"
    # The RL selector is removed; confidence ties retain the existing suite order.
    for signal in [max(signals,key=lambda s:s.confidence)]:
        sign = 1 if signal.side==Side.BUY else -1
        snap = assessment.indicators
        hour = ((bars[-1].timestamp-server_offset_sec)%86400)/86400*2*math.pi
        features = [float(signal.strategy_id==sid) for sid in STRATEGY_CLASSES] + [
            float(sign),signal.confidence,snap.adx14/50,(snap.rsi14-50)/50,
            snap.atr14/max(snap.atr_baseline,1e-9),snap.body_atr_ratio,
            snap.lower_wick_ratio if sign>0 else snap.upper_wick_ratio,
            spread_points*spec.point/max(snap.atr14,1e-9),snap.ema_slope_atr,snap.rel_volume,
            math.sin(hour),math.cos(hour),float(sign*m5),float(sign*m15),float(sign*h1)]
        context = dict(htf_m15=sign*m15,htf_h1=sign*h1,
            session=session_of(bars[-1].timestamp,server_offset_sec),ichi_m15=sign*htf_score(bars,15))
        return Candidate(signal,assessment,features,context), "SETUP"
    return None, "DIRECTION_OR_SESSION_FILTER"
