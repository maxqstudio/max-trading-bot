from __future__ import annotations
from typing import Any, Literal
from fastapi import HTTPException
from pydantic import BaseModel, Field
from backend.core.config import save_local_config


class PaperCapitalRequest(BaseModel):
    capital: float = Field(ge=1,le=1_000_000_000,allow_inf_nan=False)


def register_setup_routes(api,orch):
    def costs():
        return {"manual":{"commission_per_lot":orch.config.paper.commission_per_lot,
                          "slippage_points":orch.config.paper.slippage_points},
                "symbols":[orch.paper_costs(s) for s in orch.specs]}

    @api.get("/setup")
    async def setup():
        return {"costs":costs(),"filters":orch.filters_view(),"paper_start_equity":orch.config.paper.start_equity,
            "mt5":{"bridge_connected":orch.get_live_state_snapshot()["bridge_connected"],
                   "account_is_demo":orch.account.is_demo,"account_currency":orch.account.currency,
                   "symbols":list(orch.specs),"bridge_url":"http://127.0.0.1:8766/api/bridge/sync",
                   "bridge_token_masked":"****"+orch.env.bridge_auth_token[-4:]},
            "safety":{"trading_mode":orch.config.app.trading_mode.value,
                      "live_trading_enabled":orch.env.allow_live_trading}}

    @api.put("/setup/paper-capital")
    async def paper_capital(req:PaperCapitalRequest):
        async with orch._sync_lock:
            return await orch.reset_paper_capital(req.capital)

    @api.put("/setup/costs")
    async def put_costs(req:CostSetupRequest):
        async with orch._sync_lock:
            orch.config.paper = orch.config.paper.model_copy(update=req.model_dump())
            save_local_config("paper",orch.config.paper.model_dump())
        return costs()

    @api.put("/setup/filters")
    async def put_filters(req:FilterSetupRequest):
        async with orch._sync_lock:
            changes = req.model_dump(exclude_none=True)
            news_enabled,news_buffer = changes.pop("news_enabled",None),changes.pop("news_buffer_minutes",None)
            orch.config.filters = orch.config.filters.model_copy(update=changes)
            save_local_config("filters",orch.config.filters.model_dump())
            if news_enabled is not None:
                orch.config.shields.news_blackout_enabled = news_enabled
            if news_buffer is not None:
                orch.config.shields.news_buffer_minutes = news_buffer
            if news_enabled is not None or news_buffer is not None:
                save_local_config("shields",orch.config.shields.model_dump())
        return orch.filters_view()

class FilterSetupRequest(BaseModel):
    htf_mode: Literal["off", "on", "auto"] | None = None
    htf_timeframe: Literal["M15", "H1", "BOTH"] | None = None
    trend_strategies_require_htf: bool | None = None
    block_breakout_in_ranging: bool | None = None
    session_mode: Literal["off", "on", "auto"] | None = None
    blocked_sessions: list[Literal["asia", "london", "overlap", "newyork", "late"]] | None = None
    ichimoku_mode: Literal["off", "on", "auto"] | None = None
    ichimoku_threshold: Literal[2, 3, 4] | None = None
    min_samples: int | None = Field(default=None, ge=10, le=1000)
    news_enabled: bool | None = None
    news_buffer_minutes: int | None = Field(default=None, ge=0, le=240)

class CostSetupRequest(BaseModel):
    # null = automatic (learned from closed MT5 trades, symbol default until then)
    commission_per_lot: float | None = Field(default=None, ge=0.0, le=200.0)
    slippage_points: float | None = Field(default=None, ge=0.0, le=500.0)
