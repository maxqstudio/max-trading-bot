"""Offline acceptance using a read-only snapshot of stored Gold bars; no server or broker."""
import json
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from backend.core.config import load_trading_config
from backend.core.models import Bar, SymbolSpec
from backend.ml.filter import Sample
from backend.ml.replay import history_readiness, run_replay
from backend.ml.training import train_candidate
from backend.risk.manager import DEFAULT_SPECS


def main():
    cfg = load_trading_config(str(ROOT/"config/default.yaml"),local_path=str(ROOT/"config/bot.local.yaml"))
    path = ROOT/cfg.app.database_path
    conn = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        row = conn.execute("SELECT payload FROM kv_state WHERE key='runtime'").fetchone()
        offset = json.loads(row[0]).get("server_offset_sec",0) if row else 0
        row = conn.execute("SELECT payload FROM kv_state WHERE key='symbol_specs'").fetchone()
        spec = SymbolSpec.model_validate(json.loads(row[0])["XAUUSD"]) if row else DEFAULT_SPECS["XAUUSD"]
        now = int(time.time())//60*60
        source = [Bar.model_validate_json(r[0]) for r in conn.execute(
            "SELECT payload FROM bars WHERE symbol='XAUUSD' AND timeframe='M1' AND timestamp>=? AND timestamp<? ORDER BY timestamp",
            (now-35*86400+offset,now+offset))]
    finally:
        conn.close()
    history = history_readiness(source,now,offset)
    print("Frozen history:",history,flush=True)
    if not history["ready"]:
        raise RuntimeError(history["reason"])
    last = [0.]
    def progress(value):
        if time.monotonic()-last[0]>=20:
            print("Replay progress:",value,flush=True)
            last[0] = time.monotonic()
    dataset = run_replay(source,cfg,spec,offset,now-28*86400,now,{},progress=progress)
    samples = [Sample(**row) for row in dataset.pop("samples")]
    output = ROOT/"data/bot/qa/replay-acceptance"
    output.mkdir(parents=True,exist_ok=True)
    print("Replay result:",dataset,flush=True)
    result = train_candidate(samples,cfg,output/"models",None,dataset)
    (output/"report.json").write_text(json.dumps({"history":history,"replay":dataset,"training":result},indent=2),encoding="utf-8")
    print("Training verdict:",result.get("status"),result.get("reason"),"offline_passed",result.get("offline_passed"),flush=True)


if __name__=="__main__":
    main()
