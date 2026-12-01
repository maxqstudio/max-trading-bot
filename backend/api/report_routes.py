"""Performance reports for this bot.

Provides institutional-grade KPIs, Monte Carlo stress metrics, execution/excursion forensics,
ML confidence buckets and
breakdowns by symbol, strategy, market regime, and exit reason, plus Markdown export.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np
from fastapi import APIRouter

from backend.core.models import TradeRecord
from backend.analytics.monte_carlo import run_monte_carlo_stress

BOOK_LABELS = {"RAW":"Raw Only", "ML":"Raw + ML", "LIVE":"MT5 Account", "SIMULATOR":"Simulator"}


def _compute_stats(trades: Sequence[TradeRecord], start_equity: float, risk_pct: float) -> dict[str, Any]:
    ordered = sorted(trades, key=lambda t: t.close_time)
    n = len(ordered)
    if n == 0:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "breakeven_win_rate": None,
            "profit_factor": 0.0,
            "sharpe_ratio": 0.0,
            "expectancy_r": 0.0,
            "net_pnl": 0.0,
            "net_return_pct": 0.0,
            "gross_win": 0.0,
            "gross_loss": 0.0,
            "avg_win_money": 0.0,
            "avg_loss_money": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "payoff_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "mc_p95_dd_pct": 0.0,
            "mc_ruin_prob": 0.0,
            "avg_mfe_r": 0.0,
            "avg_mae_r": 0.0,
            "mfe_capture_pct": 0.0,
            "total_commission": 0.0,
            "avg_spread_points": 0.0,
            "avg_slippage_points": 0.0,
            "avg_hold_min": 0.0,
            "losers_after_half_r": 0,
            "best_trade_r": 0.0,
            "worst_trade_r": 0.0,
            "max_win_streak": 0,
            "max_loss_streak": 0,
        }

    rs = np.asarray([t.pnl_r for t in ordered], dtype=np.float64)
    moneys = np.asarray([t.pnl_money for t in ordered], dtype=np.float64)
    win_mask = moneys > 0
    loss_mask = ~win_mask
    n_wins = int(np.sum(win_mask))
    n_losses = int(np.sum(loss_mask))

    gross_win = float(np.sum(moneys[win_mask])) if n_wins else 0.0
    gross_loss = float(-np.sum(moneys[loss_mask])) if n_losses else 0.0
    net_pnl = gross_win - gross_loss

    pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (9.99 if gross_win > 0 else 0.0)
    avg_win_m = gross_win / n_wins if n_wins else 0.0
    avg_loss_m = gross_loss / n_losses if n_losses else 0.0
    avg_win_r = float(np.mean(rs[win_mask])) if n_wins else 0.0
    avg_loss_r = float(np.mean(rs[loss_mask])) if n_losses else 0.0
    payoff = (avg_win_m / avg_loss_m) if avg_loss_m > 1e-9 else (9.99 if avg_win_m > 0 else 0.0)
    be_wr = round(avg_loss_m / (avg_win_m + avg_loss_m), 4) if (avg_win_m > 0 and avg_loss_m > 0) else None

    eq = peak = max(start_equity, 1.0)
    max_dd = 0.0
    for m in moneys:
        eq += float(m)
        peak = max(peak, eq)
        dd = ((peak - eq) / peak) * 100.0 if peak > 0 else 0.0
        max_dd = max(max_dd, dd)

    expectancy_r = float(np.mean(rs))
    std_r = float(np.std(rs))
    sharpe = (expectancy_r / std_r) * math.sqrt(min(n, 252)) if std_r > 1e-9 else 0.0

    mc = run_monte_carlo_stress(
        [float(r) for r in rs],
        risk_per_trade_pct=risk_pct,
        iterations=500,
    )

    mfe_vals = [t.mfe_r for t in ordered]
    mae_vals = [t.mae_r for t in ordered]
    pos_mfe = [t for t in ordered if t.mfe_r > 0.05]
    mfe_cap = (
        float(np.mean([max(0.0, min(1.5, t.pnl_r / t.mfe_r)) for t in pos_mfe])) * 100.0
        if pos_mfe
        else 0.0
    )

    max_w = max_l = cur_w = cur_l = 0
    for is_w in win_mask:
        if is_w:
            cur_w += 1
            cur_l = 0
            max_w = max(max_w, cur_w)
        else:
            cur_l += 1
            cur_w = 0
            max_l = max(max_l, cur_l)

    hold_mins = [max(0.0, (t.close_time - t.open_time) / 60.0) for t in ordered if t.close_time >= t.open_time]

    return {
        "total_trades": n,
        "wins": n_wins,
        "losses": n_losses,
        "win_rate": round(n_wins / n, 4),
        "breakeven_win_rate": be_wr,
        "profit_factor": round(min(pf, 9.99), 4),
        "sharpe_ratio": round(sharpe, 4),
        "expectancy_r": round(expectancy_r, 4),
        "net_pnl": round(net_pnl, 2),
        "net_return_pct": round((net_pnl / max(start_equity, 1.0)) * 100.0, 2),
        "gross_win": round(gross_win, 2),
        "gross_loss": round(gross_loss, 2),
        "avg_win_money": round(avg_win_m, 2),
        "avg_loss_money": round(-avg_loss_m, 2),
        "avg_win_r": round(avg_win_r, 3),
        "avg_loss_r": round(avg_loss_r, 3),
        "payoff_ratio": round(min(payoff, 9.99), 2),
        "max_drawdown_pct": round(max_dd, 2),
        "mc_p95_dd_pct": round(mc.p95_max_dd_pct, 2),
        "mc_ruin_prob": round(mc.ruin_probability, 4),
        "avg_mfe_r": round(float(np.mean(mfe_vals)), 3),
        "avg_mae_r": round(float(np.mean(mae_vals)), 3),
        "mfe_capture_pct": round(mfe_cap, 1),
        "total_commission": round(sum(abs(t.commission) for t in ordered), 2),
        "avg_spread_points": round(float(np.mean([t.spread_at_entry for t in ordered])), 2),
        "avg_slippage_points": round(float(np.mean([t.slippage_points for t in ordered])), 2),
        "avg_hold_min": round(float(np.mean(hold_mins)), 1) if hold_mins else 0.0,
        "losers_after_half_r": sum(1 for t in ordered if t.pnl_money <= 0 and t.mfe_r >= 0.5),
        "best_trade_r": round(float(np.max(rs)), 3),
        "worst_trade_r": round(float(np.min(rs)), 3),
        "max_win_streak": max_w,
        "max_loss_streak": max_l,
    }


def _breakdown(
    trades: Sequence[TradeRecord],
    key_fn,
    start_equity: float,
    include_keys: Sequence[str] = (),
) -> list[dict[str, Any]]:
    groups: dict[str, list[TradeRecord]] = {k: [] for k in include_keys}
    for t in trades:
        k = str(key_fn(t) or "UNKNOWN")
        groups.setdefault(k, []).append(t)

    total_n = max(len(trades), 1)
    rows: list[dict[str, Any]] = []
    for k in sorted(groups.keys()):
        items = sorted(groups[k], key=lambda t: t.close_time)
        n = len(items)
        if n == 0:
            rows.append(
                {
                    "group": k,
                    "total_trades": 0,
                    "share_pct": 0.0,
                    "win_rate": None,
                    "profit_factor": None,
                    "expectancy_r": None,
                    "net_pnl": 0.0,
                    "max_drawdown_pct": None,
                }
            )
            continue
        wins = [t.pnl_money for t in items if t.pnl_money > 0]
        losses = [-t.pnl_money for t in items if t.pnl_money <= 0]
        gw, gl = sum(wins), sum(losses)
        pf = (gw / gl) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
        eq = peak = max(start_equity, 1.0)
        max_dd = 0.0
        for t in items:
            eq += t.pnl_money
            peak = max(peak, eq)
            max_dd = max(max_dd, ((peak - eq) / peak) * 100.0 if peak > 0 else 0.0)
        rows.append(
            {
                "group": k,
                "total_trades": n,
                "share_pct": round((n / total_n) * 100.0, 1),
                "win_rate": round(len(wins) / n, 4),
                "profit_factor": round(min(pf, 9.99), 4),
                "expectancy_r": round(sum(t.pnl_r for t in items) / n, 4),
                "net_pnl": round(gw - gl, 2),
                "max_drawdown_pct": round(max_dd, 2),
            }
        )
    rows.sort(key=lambda r: (r["total_trades"] == 0, -r["total_trades"], r["group"]))
    return rows


def _ml_live_buckets(trades: Sequence[TradeRecord]) -> list[dict[str, Any]]:
    trades = [t for t in trades if t.ml_confidence is not None]
    buckets = [
        ("< 45%", 0.0, 0.45),
        ("45% â€“ 55%", 0.45, 0.55),
        ("55% â€“ 65%", 0.55, 0.65),
        ("â‰¥ 65%", 0.65, 1.01),
    ]
    out: list[dict[str, Any]] = []
    for label, lo, hi in buckets:
        items = [t for t in trades if lo <= t.ml_confidence < hi]
        if not items:
            continue
        n = len(items)
        wins = sum(1 for t in items if t.pnl_money > 0)
        avg_pred = sum(t.ml_confidence for t in items) / n
        actual_wr = wins / n
        out.append(
            {
                "bucket": label,
                "trades": n,
                "avg_pred": round(avg_pred, 4),
                "actual_wr": round(actual_wr, 4),
                "gap": round(actual_wr - avg_pred, 4),
                "avg_r": round(sum(t.pnl_r for t in items) / n, 3),
            }
        )
    return out


def _build_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"# Performance Report â€” {report['book_label']}",
        "",
        f"- Generated: {report['generated_utc']}",
        f"- Window: {report['days_label']}",
        f"- Total Trades: {s['total_trades']} ({s['wins']}W / {s['losses']}L)",
        f"- Win Rate: {s['win_rate'] * 100:.1f}% | Profit Factor: {s['profit_factor']:.2f} | Sharpe: {s['sharpe_ratio']:.2f}",
        f"- Net PnL: ${s['net_pnl']:+.2f} ({s['net_return_pct']:+.2f}%) | Expectancy: {s['expectancy_r']:+.3f}R",
        f"- Max DD: {s['max_drawdown_pct']:.2f}% | MC P95 DD: {s['mc_p95_dd_pct']:.2f}%",
        f"- Avg MFE / MAE: +{s['avg_mfe_r']:.2f}R / {s['avg_mae_r']:.2f}R | MFE Capture: {s['mfe_capture_pct']:.1f}%",
        f"- Commission: ${s['total_commission']:.2f} | Avg Spread: {s['avg_spread_points']:.1f}pt | Avg Hold: {s['avg_hold_min']:.1f}m",
        "",
    ]

    for title, key in (
        ("## Breakdown by Symbol", "by_symbol"),
        ("## Breakdown by Strategy", "by_strategy"),
        ("## Breakdown by Regime", "by_regime"),
        ("## Breakdown by Exit Reason", "by_exit"),
    ):
        lines += [
            title,
            "",
            "| Group | Trades | Win % | PF | Exp (R) | Net ($) | Max DD (%) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        rows = report.get(key, [])
        if not rows:
            lines.append("| â€” | 0 | â€” | â€” | â€” | 0.00 | â€” |")
        else:
            for r in rows:
                wr = f"{r['win_rate'] * 100:.1f}%" if r["win_rate"] is not None else "â€”"
                pf = f"{r['profit_factor']:.2f}" if r["profit_factor"] is not None else "â€”"
                ex = f"{r['expectancy_r']:+.3f}" if r["expectancy_r"] is not None else "â€”"
                dd = f"{r['max_drawdown_pct']:.2f}%" if r["max_drawdown_pct"] is not None else "â€”"
                lines.append(
                    f"| {r['group']} | {r['total_trades']} | {wr} | {pf} | {ex} | ${r['net_pnl']:+.2f} | {dd} |"
                )
        lines.append("")
    return "\n".join(lines)


def register_report_routes(api, orch):
    @api.get("/report")
    async def report(book: str = "RAW", days: int = 0):
        key = book.upper() if book.upper() in BOOK_LABELS else "RAW"
        if key in ("RAW","ML"):
            trades = await orch.db.list_trades(limit=100000,execution_origins=["PAPER"],
                paper_book=key,paper_run_id=orch.paper_run_id)
        else:
            trades = await orch.db.list_trades(limit=100000,execution_origins=["MT5_DEMO","MT5_REAL"] if key=="LIVE" else ["SIMULATOR"])
        if days > 0:
            trades = [t for t in trades if t.close_time >= int(time.time())-days*86400]
        start = orch.config.paper.start_equity
        result = dict(generated_utc=datetime.now(timezone.utc).isoformat(),book=key,book_label=BOOK_LABELS[key],
            days=days,days_label=f"Last {days} days" if days else "All Time",
            summary=_compute_stats(trades,start,orch.config.risk.risk_per_trade_pct),leaderboard=[],
            by_symbol=_breakdown(trades,lambda t:t.symbol,start),
            by_strategy=_breakdown(trades,lambda t:t.strategy_id,start),
            by_regime=_breakdown(trades,lambda t:t.regime.value,start),
            by_exit=_breakdown(trades,lambda t:t.exit_reason,start),ml_buckets=_ml_live_buckets(trades),oos_benchmark=None)
        result["markdown_report"] = _build_markdown(result)
        return result
