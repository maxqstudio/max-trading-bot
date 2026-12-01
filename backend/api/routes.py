from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from backend.core.config import BOT_ID, MAGIC, save_local_config
from backend.core.models import BridgeSyncRequest, BridgeSyncResponse, ParameterPatch, TradingMode, utc_now_ms
from backend.core.safety import is_strong_token
from backend.core.security import apply_safe_patches, verify_bridge_token, verify_shared_token


class ModeRequest(BaseModel):
    trading_mode: TradingMode
    confirm_code: str = ""


class ConfirmRequest(BaseModel):
    confirm_code: str = ""


class KillRequest(ConfirmRequest):
    mode: str = "SOFT_PAUSE"


class ModelRequest(BaseModel):
    model_id: str


def _allowed_origins(port):
    return [f"http://127.0.0.1:{port}",f"http://localhost:{port}",
            "http://127.0.0.1:5174","http://localhost:5174"]


def create_app(orchestrator):
    orch = orchestrator
    app = FastAPI(title="Max Trading Bot API",version="1.0.0")
    app.add_middleware(CORSMiddleware,allow_origins=_allowed_origins(orch.env.api_port),
        allow_methods=["GET","POST","PUT"],allow_headers=["Content-Type","X-Control-Token","X-Bridge-Token"])

    def require_control_token(x_control_token: str | None = Header(default=None)):
        if not is_strong_token(orch.env.control_api_token):
            raise HTTPException(503,"Configure MAXBOT_CONTROL_API_TOKEN in .env.bot")
        if not verify_shared_token(x_control_token,orch.env.control_api_token):
            raise HTTPException(401,"Invalid or missing X-Control-Token")

    api = APIRouter(prefix="/api",dependencies=[Depends(require_control_token)])

    @app.get("/api/health")
    async def health():
        return dict(status="ok",bot_id=BOT_ID,magic=MAGIC,version="1.0.0",mode=orch.config.app.trading_mode)

    @app.post("/api/bridge/sync",response_model=BridgeSyncResponse)
    async def sync(req:BridgeSyncRequest,x_bridge_token:str|None=Header(default=None)):
        if not verify_bridge_token(x_bridge_token,orch.env.bridge_auth_token):
            raise HTTPException(401,"Invalid or missing X-Bridge-Token")
        try:
            return await orch.handle_bridge_sync(req)
        except ValueError as exc:
            raise HTTPException(409,str(exc)) from exc

    @api.get("/state")
    async def state():
        snap = orch.get_live_state_snapshot()
        snap["equity_curve"] = await orch.db.list_equity_curve()
        return snap

    @api.get("/signal-diagnostics")
    async def signals():
        return {"frames":list(orch.signal_diagnostics),"pipeline":"Existing M1 rules -> existing filters and risk -> Raw paper; validated CatBoost filters Raw + ML"}

    @api.get("/config")
    async def config():
        return {**orch.config.model_dump(mode="json"),"symbol_specs":[s.model_dump() for s in orch.specs.values()]}

    @api.put("/config/risk")
    async def risk_update(body:dict[str,Any]):
        if not orch.risk.paused:
            raise HTTPException(409,"Pause new entries before changing configuration")
        allowed = set(orch.config.risk.model_fields) | {"ml_min_probability"}
        if not body or set(body)-allowed:
            raise HTTPException(422,"Unsupported risk configuration field")
        patches = []
        for key,value in body.items():
            path = "ml.min_probability" if key=="ml_min_probability" else f"risk.{key}"
            patches.append(ParameterPatch(path=path,old_value=0,new_value=value))
        try:
            updated,applied = apply_safe_patches(orch.config,patches)
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        orch.config = updated
        orch.risk.config = updated.risk
        for ledger in orch.paper_books.values():
            ledger.risk.config = updated.risk.model_copy(update={"half_kelly_enabled":False})
        save_local_config("risk",updated.risk.model_dump())
        save_local_config("ml",updated.ml.model_dump())
        return {"applied":[p.model_dump() for p in applied],"model_status":orch.model_block_reason()}

    @api.post("/control/mode")
    async def mode(req:ModeRequest):
        if req.trading_mode==TradingMode.MT5_LIVE and (req.confirm_code!="LIVE" or not orch.env.allow_live_trading):
            raise HTTPException(403,"Live requires LIVE confirmation and MAXBOT_ALLOW_LIVE_TRADING=true")
        if req.trading_mode==TradingMode.SIMULATOR and orch.config.app.trading_mode!=TradingMode.SIMULATOR:
            raise HTTPException(409,"Start the dedicated --sim runtime to use Simulator")
        if orch.config.app.trading_mode==TradingMode.SIMULATOR and req.trading_mode!=TradingMode.SIMULATOR:
            raise HTTPException(409,"Restart without --sim to connect an EA")
        if req.trading_mode in (TradingMode.MT5_DEMO,TradingMode.MT5_LIVE):
            if not orch.model_selection.get("execution_approved") or orch.model_block_reason():
                raise HTTPException(409,"Validated model and prospective paper approval required")
            if orch.last_bridge_sync_ms==0 or orch.account.margin_mode!="HEDGING":
                raise HTTPException(409,"Connected independent EA on a hedging account required")
            if req.trading_mode==TradingMode.MT5_DEMO and not orch.account.is_demo:
                raise HTTPException(403,"Demo mode refuses a real account")
        orch.config.app.trading_mode = req.trading_mode
        return {"trading_mode":req.trading_mode}

    @api.post("/control/pause")
    async def pause():
        if orch.risk.killed:
            raise HTTPException(409,"Release the persistent kill switch first")
        orch.risk.paused = not orch.risk.paused
        await orch._save_runtime()
        return {"paused":orch.risk.paused}

    @api.post("/control/shield-toggle")
    async def shield():
        orch.shields.manual_shock_override = not orch.shields.manual_shock_override
        return {"enabled":orch.shields.manual_shock_override}

    @api.post("/control/kill")
    async def kill(req:KillRequest):
        if req.mode=="SOFT_PAUSE":
            orch.risk.paused = True
            await orch._save_runtime()
        elif req.mode=="FLATTEN_KILL":
            if req.confirm_code!="KILL":
                raise HTTPException(400,"Type KILL to flatten this bot's positions")
            await orch.trigger_flatten_all()
        else:
            raise HTTPException(422,"Unknown kill mode")
        return {"paused":orch.risk.paused,"killed":orch.risk.killed}

    @api.post("/control/kill/release")
    async def release(req:ConfirmRequest):
        if req.confirm_code!="RELEASE":
            raise HTTPException(400,"Type RELEASE to unlock; entries stay paused")
        orch.release_kill_switch()
        await orch._save_runtime()
        return {"paused":True,"killed":False}

    @api.post("/control/close/{ticket}")
    async def close(ticket:int):
        if not await orch.trigger_manual_close(ticket):
            raise HTTPException(404,"Owned position not found")
        return {"ok":True}

    @api.get("/ml")
    async def ml():
        return {"model":orch.ml_labeler.diagnostics(),"selection":orch.model_selection,
                "challenger":orch.challenger_labeler.diagnostics(),
                "gates":orch.config.ml.model_dump(),
                "calibration":orch.calibration_status,
                "training":await orch.get_training_status(),
                "coverage":await orch.db.get_bar_coverage(),
                "history_window":await orch.db.get_bar_coverage(since=utc_now_ms()//1000-28*86400+orch.server_offset_sec,
                                                                until=utc_now_ms()//1000+orch.server_offset_sec)}

    @api.get("/paper/compare")
    async def paper_comparison():
        return orch.get_live_state_snapshot()["paper"]

    @api.post("/ml/calibrate")
    async def calibrate():
        if orch._training_task and not orch._training_task.done():
            return {"status":"TRAINING"}
        readiness = await orch.get_training_status()
        if readiness["status"]=="TRAINING":
            return {"status":"TRAINING"}
        if not readiness["can_train"] and not readiness.get("can_prepare"):
            raise HTTPException(409,readiness["reason"])
        orch._training_task = asyncio.create_task(orch.calibrate_from_paper(force=True))
        return {"status":"QUEUED"}

    @api.post("/ml/load-candidate")
    async def load_model(req:ModelRequest):
        async with orch._sync_lock:
            try:
                return await orch.load_candidate(req.model_id)
            except (ValueError,OSError) as exc:
                raise HTTPException(409,str(exc)) from exc

    @api.post("/ml/approve")
    async def approve(req:ConfirmRequest):
        if req.confirm_code!="APPROVE":
            raise HTTPException(400,"Type APPROVE to evaluate forward acceptance")
        async with orch._sync_lock:
            try:
                return await orch.approve_model()
            except ValueError as exc:
                raise HTTPException(409,str(exc)) from exc

    @api.get("/journal")
    async def journal(mode:str="ALL",symbol:str="ALL",limit:int=100):
        trades = await orch.db.list_trades(limit=min(max(limit,1),1000),symbol=symbol)
        if mode=="LIVE":
            trades = [t for t in trades if t.execution_origin in ("MT5_DEMO","MT5_REAL")]
        elif mode in ("PAPER","FULL","RAW","ML"):
            trades = [t for t in trades if t.execution_origin=="PAPER" and t.paper_book==("ML" if mode=="ML" else "RAW")]
        elif mode=="SIMULATOR":
            trades = [t for t in trades if t.execution_origin=="SIMULATOR"]
        return {"trades":[{**t.model_dump(),"mode":t.execution_origin} for t in trades],"session_heatmap":[]}

    from backend.api.report_routes import register_report_routes
    register_report_routes(api,orch)
    from backend.api.setup_routes import register_setup_routes
    register_setup_routes(api,orch)
    app.include_router(api)

    @app.websocket("/ws/live")
    async def live(ws:WebSocket):
        token = ws.query_params.get("token")
        if not verify_shared_token(token,orch.env.control_api_token):
            await ws.close(code=4401)
            return
        if ws.headers.get("origin") and ws.headers["origin"] not in _allowed_origins(orch.env.api_port):
            await ws.close(code=4403)
            return
        await ws.accept()
        orch.ws_clients.add(ws)
        try:
            while True:
                await ws.send_json(orch.get_live_state_snapshot())
                await asyncio.sleep(1)
        except (WebSocketDisconnect,RuntimeError):
            pass
        finally:
            orch.ws_clients.discard(ws)

    dist = Path(__file__).resolve().parents[2]/"frontend"/"dist"
    if dist.is_dir():
        app.mount("/",StaticFiles(directory=dist,html=True),name="dashboard")
    return app
