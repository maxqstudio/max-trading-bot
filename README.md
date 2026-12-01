# Max Trading Bot 1.0.0

Gold/XAUUSD only. Existing scalping strategy implementations and parameters are preserved.
The old ML, DL, RL and LLM implementations are removed. CatBoost replaces the old ML.
There is no initial ML champion.

## Paper books and capital

- **Raw Only:** deterministic entries and the only ML training source.
- **Raw + ML:** a separate account applying the champion, or the initial validated
  candidate during forward evaluation. It waits while no validated model exists.

Both use the same starting capital, broker costs and existing risk rules. Settings
supports capital such as **$100**. Applying it restarts both virtual books, discards open
paper positions and resets comparison statistics; closed Raw training history is retained.
Broker minimum lots and risk limits still apply.

Agent Execution Stream offers Raw Only / Raw + ML selection and retains ML accept/reject,
warmup, training, rejection, promotion and rollback events.

## Daily training and governance

Daily and manual training replay Gold M1 history from the trailing **28 calendar days**,
with earlier bars used only for indicator warmup. Replay calls the existing deterministic
entry/risk/filter/exit engine using a historical clock and a separate in-memory account.
There is no requirement to run paper for 28 days before the first training attempt.

Replay outcomes have BACKTEST provenance and stay outside the live paper journal, capital,
positions and forward promotion evidence. A separate `data/bot/raw-replay.json` cache is
keyed by source data, engine code, configuration, capital, broker spec, offset, news and costs.
When history is unavailable, closed Raw Only paper outcomes remain a fallback. Other
books, simulator and broker trades never enter training. When eligible forward Raw paper
exists, replay labels must end before its earliest entry; forward outcomes take over from
that boundary. Overlapping replay labels are purged instead of double-counted.

The panel shows history, replay progress, outcome counts, training results and source.
Manual replay/training is available after the historical range and warmup are present;
otherwise it requires eligible paper samples. Missing history is retried every minute;
completed attempts keep the daily schedule. Insufficient outcomes stay HOLD (at least
1,800 records and 100 independent entry times initially with default settings). No gates
are lowered to make a model train or promote.

M1 replay assumes adverse extremes before favourable extremes for existing positions,
stored spreads and configured costs. Unclosed positions are excluded. It is not tick
reconstruction: historical DST, news completeness and exact session-gap completeness
remain unverified. Prospective paper evidence is still required for promotion.

`npm --prefix frontend test` checks panel rendering without a browser or server.
`python scripts/test_replay_history.py` runs read-only offline acceptance against stored
history and writes only QA results under `data/bot/qa/replay-acceptance`.

Training, early stopping, sigmoid calibration and testing are chronological and separate,
with purged overlapping labels and an embargo. A first ML candidate must beat deterministic
results; subsequent challengers must beat the current champion. Failed candidates do not
replace the champion. Forward-test weights remain frozen.

Existing governance thresholds are retained:

| Gate | Requirement |
|---|---|
| OOS | 20 trades, PF >= 1.20, positive expectancy, DD <= 3% |
| Monte Carlo | 1,000 iterations, P95 DD <= 4.50%, ruin probability <= 1% |
| Benchmark | OOS Sharpe at least as good, plus positive improvement over Raw/champion |
| Calibration | Prior/logistic comparisons; challenger Brier improvement >= 0.005 |
| Forward shadow | 15 trades, PF >= 1.15, positive R, DD <= 3%, plus benchmark improvement |
| Promotion | Explicit approval; no strategy-parameter, app-version or trading-mode change |
| Rollback | Existing 1.50% drawdown guard restores the preceding champion or Raw baseline |

Insufficient data is HOLD. Profitability and immunity to overfitting are not guaranteed.

## Setup and isolation

Double-click **start_all.bat** (or start_mt5_paper.bat). It prepares/repairs the Python
environment, installs dependencies, builds an outdated dashboard, verifies changed
installations, and installs/compiles MaxTradingBotBridge into detected MT5 terminals.
Then it starts the paper backend and opens the authenticated dashboard after readiness.
Subsequent starts reuse current dependencies/builds and refresh the EA when needed.

Use start_all.bat --setup to force dependency installation and dashboard rebuilding.
setup_and_test.bat performs the same preparation and tests without starting the backend.
start_simulator.bat skips the MT5 EA step. Python 3.12, Node.js and an initialized MT5
terminal are prerequisites for the default MT5 path. Build verification does not run the robot.

| Setting | Value |
|---|---|
| Backend / dev UI | 127.0.0.1:8766 / 5174 |
| EA / magic | MaxTradingBotBridge / 20261201 |
| Environment | .env.bot, MAXBOT_ variables |
| Local settings / data | config/bot.local.yaml / data/bot/ |
| Browser token key | maxbot_control_token |

Use a hedging account to isolate positions from V2 on the same symbol. Equity and margin
remain shared on the same MT5 account. See [MT5 setup](mql5/README_MT5_SETUP.md).
Runtime starts in SHADOW_ONLY with live authorization disabled; promotion does not enable
real money. Python 3.12 and Node.js are required.

## Verification

```powershell
& ./.venv-bot/Scripts/python.exe -m pytest -q
npm --prefix frontend run build
```

Manual candidate training is also available through scripts/train_catboost.py in the bot
environment. It uses the same trailing Raw dataset and never promotes a model.
tests/test_strategy_preservation.py checks against the initial clone.
GitHub publishing remains deferred.
