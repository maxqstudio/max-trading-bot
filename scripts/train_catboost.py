"""Train a candidate from this bot's closed deterministic paper trades; never promotes."""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.core.config import config_fingerprint, load_trading_config
from backend.engine.signals import FEATURE_NAMES
from backend.ml.filter import Sample,CatBoostFilter
from backend.core.models import utc_now_ms
from backend.ml.training import train_candidate
from backend.storage.database import Database


async def run():
    config = load_trading_config()
    db = Database(config.app.database_path)
    await db.connect()
    try:
        cutoff = utc_now_ms()//1000-config.ml.lookback_days*86400
        records = await db.list_trades(limit=1000000,execution_origins=["PAPER"],paper_book="RAW",symbol="XAUUSD",
            opened_after=cutoff,closed_after=cutoff,config_fingerprint=config_fingerprint(config))
        selection = await db.get_kv("model_selection") or {}
    finally:
        await db.close()
    records = [t for t in records if t.execution_origin=="PAPER"
        and t.config_fingerprint==config_fingerprint(config) and len(t.entry_features)==len(FEATURE_NAMES)]
    samples = [Sample(t.entry_features,t.open_time,t.close_time,t.pnl_r) for t in records]
    champion = None
    if selection.get("champion_id"):
        import re
        model_id = selection["champion_id"]
        if not re.fullmatch(r"CB-[a-f0-9]{16}",model_id):
            raise ValueError("Invalid champion identifier")
        champion = CatBoostFilter.load(Path(config.app.snapshots_dir)/model_id,expected_features=FEATURE_NAMES)
        if champion.metadata["config_fingerprint"]!=config_fingerprint(config):
            champion = None
    return await asyncio.to_thread(train_candidate,samples,config,Path(config.app.snapshots_dir),champion)


if __name__=="__main__":
    os.chdir(ROOT)
    print(json.dumps(asyncio.run(run()),indent=2))
