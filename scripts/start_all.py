"""One click: prepare dependencies/dashboard/EA, then start the paper bot and open its UI."""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import setup_all

URL = "http://127.0.0.1:8766"


def port_available():
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1",8766))
            return True
        except OSError:
            return False


def existing_bot():
    try:
        with urllib.request.urlopen(URL+"/api/health",timeout=1) as response:
            data = json.load(response)
        if data.get("bot_id")=="max-trading-bot" and data.get("magic")==20261201:
            return data
    except (OSError,ValueError):
        pass
    return None


def open_dashboard():
    token = setup_all.env_value("MAXBOT_CONTROL_API_TOKEN")
    # The fragment is consumed by the existing UI and is never sent in HTTP requests.
    address = URL+"/#token="+token if token else URL
    webbrowser.open(address)


def wait_for_backend(child,*,timeout=60):
    deadline = time.monotonic()+timeout
    while time.monotonic()<deadline and child.poll() is None:
        if existing_bot() is not None:
            return True
        time.sleep(.5)
    return False


def launch(py,sim):
    command = [str(py),"-m","backend.main"]+(["--sim"] if sim else [])
    print(f"Max Trading Bot 1.0.0: {URL}")
    print("Mode: simulator" if sim else "Mode: MT5 paper / SHADOW_ONLY")
    if not sim:
        print("EA ready: MaxTradingBotBridge, Gold only, magic 20261201.")
        print("In MT5, allow WebRequest to "+URL+" and attach MaxTradingBotBridge to its own XAUUSD chart.")
    print("Close this console or press Ctrl+C to stop.")
    child = subprocess.Popen(command,cwd=ROOT)
    try:
        if not wait_for_backend(child):
            print("[ERROR] Backend did not become ready. See its console output above.")
            if child.poll() is None:
                child.terminate()
            return child.wait() or 1
        open_dashboard()
        return child.wait()
    except KeyboardInterrupt:
        if child.poll() is None:
            child.terminate()
        child.wait()
        return 0


def main(argv=None):
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description="Max Trading Bot: one-click setup and startup")
    parser.add_argument("--sim",action="store_true",help="Run the simulator without installing an MT5 EA")
    parser.add_argument("--setup",action="store_true",help="Force dependency installation and dashboard rebuild")
    args = parser.parse_args(argv)
    try:
        if not port_available():
            current = existing_bot()
            if current is None:
                raise RuntimeError("Port 8766 is occupied by another application; it was not stopped.")
            if (current.get("mode")=="SIMULATOR")!=args.sim:
                raise RuntimeError("The bot is already running in another mode. Stop it before changing mode.")
            print("[OK] This bot is already running; opening its dashboard.")
            open_dashboard()
            return 0
        py = setup_all.prepare_install(sim_mode=args.sim,force=args.setup)
        return launch(py,args.sim)
    except (RuntimeError,OSError,subprocess.CalledProcessError) as exc:
        print(f"[ERROR] Startup stopped: {exc}")
        return 1


if __name__=="__main__":
    raise SystemExit(main())
