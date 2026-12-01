"""Launcher checks use fake processes and temporary terminal folders; never start a robot."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts import setup_all, start_all


@pytest.fixture(autouse=True)
def restore_working_directory(monkeypatch):
    monkeypatch.chdir(Path.cwd())


@pytest.mark.parametrize("args,sim,force",[([],False,False),(["--sim"],True,False),(["--setup"],False,True)])
def test_start_all_prepares_everything_before_launch(tmp_path,monkeypatch,args,sim,force):
    calls=[]
    monkeypatch.setattr(start_all,"ROOT",tmp_path)
    monkeypatch.setattr(start_all,"port_available",lambda:True,raising=False)
    monkeypatch.setattr(setup_all,"prepare_install",lambda **kw:(calls.append(("prepare",kw)) or tmp_path/"python.exe"),raising=False)
    monkeypatch.setattr(start_all,"launch",lambda py,is_sim:(calls.append(("launch",is_sim)) or 7),raising=False)
    assert start_all.main(args)==7
    assert calls==[("prepare",{"sim_mode":sim,"force":force}),("launch",sim)]


@pytest.mark.parametrize("sim",[False,True])
def test_preparation_installs_ea_for_mt5_and_skips_it_for_simulator(tmp_path,monkeypatch,sim):
    calls=[]
    monkeypatch.setattr(setup_all,"ROOT",tmp_path)
    monkeypatch.setattr(setup_all,"ensure_env_and_token",lambda:"test-bridge-token-"+"a"*32)
    monkeypatch.setattr(setup_all,"ensure_python",lambda **kw:(tmp_path/"python.exe",True),raising=False)
    monkeypatch.setattr(setup_all,"ensure_dashboard",lambda **kw:True,raising=False)
    monkeypatch.setattr(setup_all,"verify_tests",lambda py:calls.append("tests"),raising=False)
    monkeypatch.setattr(setup_all,"install_mt5_ea",lambda token:calls.append("ea"),raising=False)
    assert setup_all.prepare_install(sim_mode=sim)==tmp_path/"python.exe"
    assert calls==(["tests"] if sim else ["tests","ea"])


def test_failed_setup_cannot_launch_a_backend(tmp_path,monkeypatch):
    monkeypatch.setattr(start_all,"ROOT",tmp_path)
    monkeypatch.setattr(start_all,"port_available",lambda:True,raising=False)
    def fail(**kw):
        raise RuntimeError("EA compilation failed")
    monkeypatch.setattr(setup_all,"prepare_install",fail,raising=False)
    monkeypatch.setattr(start_all,"launch",lambda *a:pytest.fail("backend must not start"),raising=False)
    assert start_all.main([])==1


def test_existing_bot_reopens_dashboard_without_reinstalling_or_starting_a_second_process(tmp_path,monkeypatch):
    monkeypatch.setattr(start_all,"ROOT",tmp_path)
    monkeypatch.setattr(start_all,"port_available",lambda:False,raising=False)
    monkeypatch.setattr(start_all,"existing_bot",lambda:{"bot_id":"max-trading-bot","magic":20261201,"mode":"SHADOW_ONLY"},raising=False)
    monkeypatch.setattr(setup_all,"prepare_install",lambda **kw:pytest.fail("do not reinstall a running bot"),raising=False)
    opened=[]
    monkeypatch.setattr(start_all,"open_dashboard",lambda:opened.append(True),raising=False)
    assert start_all.main([])==0
    assert opened==[True]


def test_dashboard_rebuilds_when_sources_change(tmp_path,monkeypatch):
    monkeypatch.setattr(setup_all,"ROOT",tmp_path)
    front=tmp_path/"frontend"
    (front/"src").mkdir(parents=True)
    (front/"src/App.tsx").write_text("export default 'new';")
    (front/"package-lock.json").write_text('{}')
    (front/"package.json").write_text('{}')
    monkeypatch.setattr(setup_all.shutil,"which",lambda name:"npm.cmd")
    calls=[]
    def run(cmd,**kw):
        calls.append(cmd)
        if cmd[-2:]==["run","build"]:
            (front/"dist").mkdir(exist_ok=True)
            (front/"dist/index.html").write_text('<html>built</html>')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(setup_all.subprocess,"run",run)
    assert setup_all.ensure_dashboard() is True
    assert any(cmd[-1]=="ci" for cmd in calls)
    assert any(cmd[-2:]==["run","build"] for cmd in calls)
    calls.clear()
    assert setup_all.ensure_dashboard() is False
    assert calls==[]


def test_ea_install_failure_is_not_reported_as_success(monkeypatch):
    from scripts import mt5_ea
    monkeypatch.setattr(mt5_ea,"ensure_ea",lambda token:[])
    with pytest.raises(RuntimeError,match="MT5"):
        setup_all.install_mt5_ea("a"*40)


def test_batch_forwards_arguments_and_preserves_failure_exit_code():
    root=Path(__file__).resolve().parents[1]
    source=(root/"start_all.bat").read_text()
    assert '%*' in source
    assert 'MAXBOT_EXIT_CODE' in source


def test_missing_python_environment_and_dependencies_are_installed_then_reused(tmp_path,monkeypatch):
    monkeypatch.setattr(setup_all,"ROOT",tmp_path)
    (tmp_path/"pyproject.toml").write_text('[project]\nname="example"\n')
    py=setup_all.venv_python()
    calls=[]
    installed=False
    def run(command,**kw):
        nonlocal installed
        calls.append(command)
        if "venv" in command:
            py.parent.mkdir(parents=True)
            py.write_text("fake executable")
        if "pip" in command:
            installed=True
        return SimpleNamespace(returncode=0 if installed or "venv" in command else 1)
    monkeypatch.setattr(setup_all.subprocess,"run",run)
    assert setup_all.ensure_python()==(py,True)
    assert "venv" in calls[0]
    assert any("pip" in command for command in calls)
    calls.clear()
    assert setup_all.ensure_python()==(py,False)
    assert not any("pip" in command for command in calls)


def test_valid_existing_environment_without_stamp_is_reused(tmp_path,monkeypatch):
    monkeypatch.setattr(setup_all,"ROOT",tmp_path)
    (tmp_path/"pyproject.toml").write_text('[project]\nname="example"\n')
    py=setup_all.venv_python()
    py.parent.mkdir(parents=True)
    py.write_text("existing environment")
    calls=[]
    monkeypatch.setattr(setup_all.subprocess,"run",lambda cmd,**kw:(calls.append(cmd) or SimpleNamespace(returncode=0)))
    assert setup_all.ensure_python()==(py,False)
    assert not any("pip" in cmd for cmd in calls)


def test_script_changes_do_not_reinstall_frontend_dependencies(tmp_path,monkeypatch):
    monkeypatch.setattr(setup_all,"ROOT",tmp_path)
    front=tmp_path/"frontend"
    (front/"node_modules/react").mkdir(parents=True)
    (front/"node_modules/react/package.json").write_text('{"version":"19.0.0"}')
    (front/"package.json").write_text('{"dependencies":{"react":"^19.0.0"},"scripts":{"test":"new command"}}')
    (front/"package-lock.json").write_text('{"packages":{"node_modules/react":{"version":"19.0.0"}}}')
    (front/"dist").mkdir()
    (front/"dist/index.html").write_text("built")
    monkeypatch.setattr(setup_all.subprocess,"run",lambda *a,**kw:pytest.fail("No install or build needed"))
    assert setup_all.ensure_dashboard() is False


def test_uninstalled_optional_platform_packages_do_not_force_reinstall(tmp_path,monkeypatch):
    import json
    monkeypatch.setattr(setup_all,"ROOT",tmp_path)
    front=tmp_path/"frontend"
    (front/"node_modules").mkdir(parents=True)
    (front/"package.json").write_text('{}')
    (front/"package-lock.json").write_text(json.dumps({"packages":{
        "node_modules/linux-only":{"version":"1.0.0","optional":True,"os":["linux"]}}}))
    (front/"node_modules/.package-lock.json").write_text('{"packages":{}}')
    (front/"dist").mkdir()
    (front/"dist/index.html").write_text("built")
    monkeypatch.setattr(setup_all.subprocess,"run",lambda *a,**kw:pytest.fail("Do not reinstall for another platform"))
    assert setup_all.ensure_dashboard() is False


def test_launch_waits_for_backend_readiness_before_opening_the_dashboard(tmp_path,monkeypatch):
    monkeypatch.setattr(start_all,"ROOT",tmp_path)
    calls=[]
    child=SimpleNamespace(wait=lambda:0,poll=lambda:None)
    monkeypatch.setattr(start_all.subprocess,"Popen",lambda cmd,**kw:(calls.append(("spawn",cmd)) or child))
    monkeypatch.setattr(start_all,"wait_for_backend",lambda process:(calls.append(("ready",process)) or True))
    monkeypatch.setattr(start_all,"open_dashboard",lambda:calls.append(("browser",None)))
    assert start_all.launch(tmp_path/"python.exe",False)==0
    assert [item[0] for item in calls]==["spawn","ready","browser"]
    assert calls[0][1]==[str(tmp_path/"python.exe"),"-m","backend.main"]


def test_failed_backend_startup_does_not_open_the_browser_or_report_success(monkeypatch):
    calls=[]
    child=SimpleNamespace(wait=lambda:0,poll=lambda:0)
    monkeypatch.setattr(start_all.subprocess,"Popen",lambda *a,**kw:child)
    monkeypatch.setattr(start_all,"wait_for_backend",lambda *a:False)
    monkeypatch.setattr(start_all,"open_dashboard",lambda:pytest.fail("do not open an unready dashboard"))
    assert start_all.launch(Path("python.exe"),False)==1
