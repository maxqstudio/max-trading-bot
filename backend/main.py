from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from backend.api.routes import create_app
from backend.bridge.simulator import SimulatedMT5Bridge
from backend.core.config import EnvSettings, load_trading_config
from backend.core.models import TradingMode
from backend.engine.orchestrator import TradingOrchestrator
from backend.storage.database import Database
from backend.notifications.telegram_bot import TelegramControlBot


def build_runtime(sim_mode=False,config_path="config/default.yaml"):
    config = load_trading_config(config_path)
    env = EnvSettings()
    if sim_mode:
        config.app.trading_mode = TradingMode.SIMULATOR
        config.app.database_path = "data/bot/simulator/trading.db"
        config.app.kill_switch_path = "data/bot/simulator/kill_switch.json"
        config.app.snapshots_dir = "data/bot/simulator/models"
    db = Database(config.app.database_path)
    orch = TradingOrchestrator(config,env,db)
    telegram = TelegramControlBot(env.telegram_bot_token,env.telegram_chat_id,orch)
    simulator = SimulatedMT5Bridge(symbols=config.instruments.symbols,seed=42) if sim_mode else None

    @asynccontextmanager
    async def lifespan(_):
        await db.connect()
        await orch.initialize_from_storage()
        telegram.start()
        task = None
        async def calibration_loop():
            while True:
                try:
                    await orch.calibrate_from_paper(force=True)
                except Exception:
                    import logging
                    logging.getLogger(__name__).exception("Paper calibration failed; deterministic paper continues")
                delay = 60 if orch.calibration_status.get("status")=="WAITING_HISTORY" else config.ml.training_interval_minutes*60
                await asyncio.sleep(delay)
        calibration_task = asyncio.create_task(calibration_loop()) if not sim_mode else None
        if simulator is not None:
            bootstrap = simulator.generate_bootstrap_bars(count=500)
            for sym,bars in bootstrap.items():
                await db.save_bars(bars)
                orch.bars[sym].clear()
                orch.bars[sym].extend(bars)
            async def loop():
                while True:
                    req = simulator.step_and_build_sync(close_bar_every=6)
                    response = await orch.handle_bridge_sync(req)
                    simulator.execute_commands(response.commands)
                    await asyncio.sleep(.45)
            task = asyncio.create_task(loop())
        try:
            yield
        finally:
            if calibration_task:
                calibration_task.cancel()
                await asyncio.gather(calibration_task,return_exceptions=True)
            if task:
                task.cancel()
                await asyncio.gather(task,return_exceptions=True)
            await orch.stop_background_tasks()
            await telegram.stop()
            await db.close()

    app = create_app(orch)
    app.router.lifespan_context = lifespan
    return app,orch,env


def main():
    parser = argparse.ArgumentParser(description="Max Trading Bot: deterministic M1/M5 scalping")
    parser.add_argument("--sim",action="store_true")
    parser.add_argument("--config",default="config/default.yaml")
    args = parser.parse_args()
    app,_,env = build_runtime(args.sim,args.config)
    import uvicorn
    uvicorn.run(app,host=env.api_host,port=env.api_port)


if __name__=="__main__":
    main()
