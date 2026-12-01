"""Existing OOS, Monte Carlo and forward gates, applied to ML models rather than strategy patches."""
from backend.analytics.monte_carlo import run_monte_carlo_stress


def oos_gate(candidate,benchmark,config):
    cfg = config.ml
    checks = [
        (candidate["trades"]>=cfg.min_test_trades,"Insufficient OOS trades"),
        (candidate["profit_factor"]>=cfg.min_profit_factor,"OOS profit factor below 1.20"),
        (candidate["expectancy_r"]>0,"Non-positive OOS expectancy"),
        (candidate["max_drawdown_pct"]<=cfg.oos_max_drawdown_pct,"OOS drawdown exceeded"),
        (candidate["mc_p95_dd_pct"]<=cfg.monte_carlo_p95_max_dd_pct,"Monte Carlo P95 drawdown exceeded"),
        (candidate["mc_ruin_prob"]<=cfg.monte_carlo_max_ruin_probability,"Monte Carlo ruin probability exceeded 1%"),
    ]
    if benchmark is not None:
        checks += [(benchmark["trades"]<cfg.min_test_trades or candidate["sharpe_ratio"]>=benchmark["sharpe_ratio"],"OOS Sharpe did not beat benchmark"),
                   (candidate["net_r"]>benchmark["net_r"],"Candidate did not improve on champion or deterministic engine")]
    return next((reason for passed,reason in checks if not passed),None)


def stress_metrics(pnl,config):
    stress = run_monte_carlo_stress(list(pnl),risk_per_trade_pct=config.risk.risk_per_trade_pct,
                                   iterations=config.ml.monte_carlo_iterations,seed=42)
    return {"mc_p95_dd_pct":stress.p95_max_dd_pct,"mc_ruin_prob":stress.ruin_probability}
