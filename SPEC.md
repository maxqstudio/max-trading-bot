# Max Trading Bot 1.0.0 — merged scope

User direction, 2026-12-01. Local implementation, build and testing only.
The owner runs the robot. No further server startup or screenshots after testing.

## Deterministic engine

Preserve existing strategy source and parameters, risk, shields, exits, paper holding
period and market-filter rules. Remove old ML/DL/RL/LLM implementations. After removing
RL strategy weighting, select the highest-confidence existing setup deterministically.
Do not add mandatory M5 confirmation or change strategy thresholds.

The explicit market change is Gold/XAUUSD only. Name/version remain Max Trading Bot
1.0.0 after ML promotions.

## Paper and training

Raw Only and Raw + ML have separate positions, risk ledgers and statistics. Settings
restarts both at the same capital, including $100, while retaining closed Raw history
and existing broker lot/risk limits. Retain ML events in Agent Execution Stream and
provide Raw Only / Raw + ML selection.

Start without a champion. Raw Only runs immediately; Raw + ML waits for a validated
initial candidate. Once a champion exists, Raw + ML uses it and a subsequent challenger
uses the existing internal shadow-validation stage.

Train daily or manually from deterministic Raw replay over the last 28 days, with closed
Raw Only paper trades as a fallback when historical data is unavailable. Reuse existing
entry, risk, filter and exit methods; use an isolated account and historical clock.
Keep replay outcomes outside prospective paper and promotion evidence. For training,
purge replay labels at the earliest eligible forward Raw entry, then append actual Raw
paper outcomes from that point onward. Display replay progress, provenance and assumptions.
Exclude other books and simulator/broker outcomes. Keep fit, early-stopping, calibration
and test partitions chronological, purged and separate. Freeze forward-test weights.

Initial ML must beat deterministic results; later challengers must beat the champion.
Reject failed candidates without replacing the champion. Preserve existing OOS/Monte
Carlo/shadow/approval/rollback gates: 20 OOS trades, PF 1.20, positive expectancy, DD 3%;
1,000 Monte Carlo iterations, P95 DD 4.5%, ruin <=1%; 15 shadow trades, PF 1.15, positive R,
DD 3%; operator approval; 1.5% rollback; challenger OOS Brier improvement 0.005.

## Isolation and acceptance

The owner's start_all.bat performs automatic dependency/environment repair, dashboard
build, installation checks, independent EA installation/compilation, backend startup
and dashboard opening after readiness. setup_and_test.bat prepares the same installation
without starting a backend. Launcher tests use mocked processes and temporary terminals.

Backend 8766, dev UI 5174, MaxTradingBotBridge, magic 20261201; separate .env.bot,
config/bot.local.yaml and data/bot. Do not attach an EA or enable broker orders during
verification. Check strategy preservation, Gold isolation, capital reset, book independence,
Raw-only trailing-window training, champion comparisons, governance, persistence, auth,
frontend build and EA compilation. GitHub work is deferred.
