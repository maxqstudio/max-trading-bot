# Independent EA setup

1. Open MT5 once so its terminal data folder exists, then double-click `start_all.bat`.
   The launcher prepares dependencies/dashboard/tokens and automatically installs and
   compiles **MaxTradingBotBridge** with its own preset. It does not replace the V2 EA.
2. The dashboard opens automatically after the backend is ready. For setup/testing only,
   use `setup_and_test.bat`; it installs the EA but does not start the backend.
3. In MT5, allow WebRequest for `http://127.0.0.1:8766`.
4. Attach **MaxTradingBotBridge** to its own chart. Its URL must be
   `http://127.0.0.1:8766/api/bridge/sync`, magic **20261201**, and BridgeAuthToken
   must match MAXBOT_BRIDGE_AUTH_TOKEN in `.env.bot`.
5. Subsequent `start_all.bat` / `start_mt5_paper.bat` runs check the installation and EA,
   then open [the dashboard](http://127.0.0.1:8766). No separate installer command is required.

A hedging account is required to keep per-symbol positions separate from V2.
The backend defaults to deterministic paper with an empty CatBoost model and no champion.
No model is required to collect paper trades. Candidate training and calibration use
closed paper outcomes; broker execution remains gated by model promotion and trading mode.
Do not attach the V2 MaxTradingBridge to this backend.
