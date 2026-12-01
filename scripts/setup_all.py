"""Shared, idempotent preparation for the one-click launcher and setup-only command."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
ENV_FILE = ROOT/".env.bot"


def ensure_env_and_token():
    values = {}
    if ENV_FILE.exists():
        values = dict(line.split("=",1) for line in ENV_FILE.read_text(encoding="utf-8").splitlines()
                      if "=" in line and not line.lstrip().startswith("#"))
    for name in ("MAXBOT_BRIDGE_AUTH_TOKEN","MAXBOT_CONTROL_API_TOKEN"):
        if len(values.get(name,"").strip())<24:
            values[name] = secrets.token_urlsafe(32)
    values.setdefault("MAXBOT_ALLOW_LIVE_TRADING","false")
    values["MAXBOT_API_HOST"] = "127.0.0.1"
    values["MAXBOT_API_PORT"] = "8766"
    ENV_FILE.write_text("\n".join(f"{k}={v}" for k,v in values.items())+"\n",encoding="utf-8")
    return values["MAXBOT_BRIDGE_AUTH_TOKEN"]


def env_value(key):
    if not ENV_FILE.exists():
        return ""
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith(key+"="):
            return line.split("=",1)[1].strip()
    return ""


def ensure_control_token():
    ensure_env_and_token()
    return env_value("MAXBOT_CONTROL_API_TOKEN")


def venv_python():
    return ROOT/".venv-bot"/("Scripts/python.exe" if os.name=="nt" else "bin/python")


def _digest(paths):
    checksum = hashlib.sha256()
    for path in paths:
        checksum.update(path.read_bytes())
    return checksum.hexdigest()


def ensure_python(*,force=False):
    py = venv_python()
    created = not py.exists()
    if created:
        command = ["py","-3.12"] if os.name=="nt" else [sys.executable]
        subprocess.run(command+["-m","venv",str(ROOT/".venv-bot")],cwd=ROOT,check=True)
    if not py.exists():
        raise RuntimeError("Could not create .venv-bot; install Python 3.12 and try again")
    probe_command = [str(py),"-c",
        "import sys; assert (3,11)<=sys.version_info[:2]<(3,15); "
        "import fastapi,uvicorn,numpy,sklearn,httpx,yaml,aiosqlite,pydantic_settings,catboost,pytest; "
        "from importlib.metadata import version; assert version('catboost')=='1.2.10'; "
        "import tomllib; from pathlib import Path; "
        "from pip._vendor.packaging.requirements import Requirement; "
        "p=tomllib.loads(Path('pyproject.toml').read_text(encoding='utf-8'))['project']; "
        "rs=[Requirement(r) for r in p.get('dependencies',[])+p.get('optional-dependencies',{}).get('dev',[])]; "
        "assert all(version(r.name) in r.specifier for r in rs if r.marker is None or r.marker.evaluate())"]
    probe = subprocess.run(probe_command,cwd=ROOT,capture_output=True)
    signature = _digest([ROOT/"pyproject.toml"])
    stamp = ROOT/".venv-bot"/".maxbot-dependencies.sha256"
    current = stamp.read_text(encoding="utf-8").strip() if stamp.exists() else ""
    changed = created or force or probe.returncode!=0
    if changed:
        print("[SETUP] Installing/updating Python dependencies...")
        subprocess.run([str(py),"-m","pip","install","-e",".[dev]"],cwd=ROOT,check=True)
        verified = subprocess.run(probe_command,cwd=ROOT,capture_output=True)
        if verified.returncode!=0:
            raise RuntimeError("Python dependencies are still unusable after installation; see the pip output above")
        stamp.write_text(signature,encoding="utf-8")
    else:
        print("[OK] Python environment and dependencies ready")
        if current!=signature:
            stamp.write_text(signature,encoding="utf-8")
    return py,changed


def dashboard_is_current():
    front = ROOT/"frontend"
    built = front/"dist/index.html"
    if not built.exists():
        return False
    sources = [p for folder in ("src","public") for p in (front/folder).rglob("*") if p.is_file()]
    sources += [p for p in front.iterdir() if p.is_file() and p.suffix in (".json",".ts",".html")]
    return all(built.stat().st_mtime_ns>=p.stat().st_mtime_ns for p in sources)


def ensure_dashboard(*,force=False):
    front = ROOT/"frontend"
    package = json.loads((front/"package.json").read_text(encoding="utf-8"))
    lock = json.loads((front/"package-lock.json").read_text(encoding="utf-8"))
    required = {**package.get("dependencies",{}),**package.get("devDependencies",{})}
    dependencies_ready = (front/"node_modules").is_dir()
    for name in required:
        manifest = front/"node_modules"/name/"package.json"
        expected = lock.get("packages",{}).get("node_modules/"+name,{}).get("version")
        try:
            dependencies_ready &= expected is not None and json.loads(manifest.read_text(encoding="utf-8")).get("version")==expected
        except (OSError,ValueError):
            dependencies_ready = False
    signature = _digest([front/"package-lock.json"])
    stamp = front/"node_modules/.maxbot-lock.sha256"
    current = stamp.read_text(encoding="utf-8").strip() if stamp.exists() else ""
    install_needed = force or not dependencies_ready
    # A changed dependency graph requires reinstall; a missing/legacy stamp alone does not.
    installed_lock = front/"node_modules/.package-lock.json"
    if dependencies_ready and installed_lock.exists():
        try:
            actual = json.loads(installed_lock.read_text(encoding="utf-8")).get("packages",{})
            wanted = {k:v for k,v in lock.get("packages",{}).items() if k}
            install_needed |= any(actual.get(k)!=v for k,v in wanted.items()
                                  if not v.get("optional") or k in actual)
        except (OSError,ValueError):
            install_needed = True
    if not install_needed and current!=signature:
        stamp.write_text(signature,encoding="utf-8")
    build_needed = force or install_needed or not dashboard_is_current()
    if not build_needed:
        print("[OK] Dashboard build is current")
        return False
    npm = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm:
        raise RuntimeError("Node.js/npm is required to build the dashboard")
    if install_needed:
        print("[SETUP] Installing dashboard dependencies...")
        subprocess.run([npm,"--prefix",str(front),"ci"],cwd=ROOT,check=True)
        stamp.parent.mkdir(parents=True,exist_ok=True)
        stamp.write_text(signature,encoding="utf-8")
    print("[SETUP] Building dashboard...")
    subprocess.run([npm,"--prefix",str(front),"run","build"],cwd=ROOT,check=True)
    if not (front/"dist/index.html").exists():
        raise RuntimeError("Dashboard build did not produce frontend/dist/index.html")
    return True


def verify_tests(py):
    print("[SETUP] Verifying tests before startup...")
    subprocess.run([str(py),"-m","pytest","-q"],cwd=ROOT,check=True)


def install_mt5_ea(token):
    from scripts import mt5_ea
    results = mt5_ea.ensure_ea(token)
    if not results:
        raise RuntimeError("No MT5 terminal found for EA installation. Open MT5 once, then run start_all.bat again.")
    if not any(result.compiled is True for result in results):
        raise RuntimeError("MT5 EA compilation failed or MetaEditor is missing. See the installer messages above.")
    if any(result.compiled is not True for result in results):
        print("[WARN] Some MT5 terminals need attention; a compiled bot EA is ready in at least one terminal")
    return results


def prepare_install(*,sim_mode=False,force=False,run_tests=False):
    token = ensure_env_and_token()
    py,python_changed = ensure_python(force=force)
    dashboard_changed = ensure_dashboard(force=force)
    if run_tests or python_changed or dashboard_changed or force:
        verify_tests(py)
    if sim_mode:
        print("[OK] Simulator selected; no MT5 EA installation needed")
    else:
        print("[SETUP] Installing/updating the independent MaxTradingBotBridge EA...")
        install_mt5_ea(token)
    return py


def main(argv=None):
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description="Prepare dependencies, dashboard, tests and the independent MT5 EA")
    parser.add_argument("--sim",action="store_true",help="Prepare simulator without installing an MT5 EA")
    parser.add_argument("--force",action="store_true",help="Reinstall dependencies and rebuild the dashboard")
    args = parser.parse_args(argv)
    try:
        prepare_install(sim_mode=args.sim,force=args.force,run_tests=True)
    except (RuntimeError,OSError,subprocess.CalledProcessError) as exc:
        print(f"[ERROR] Setup failed: {exc}")
        return 1
    print("[OK] Setup verified. No robot started by this setup-only command.")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
