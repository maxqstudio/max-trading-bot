from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from backend.core.models import TradingMode

BOT_ID = "max-trading-bot"
MAGIC = 20261201
API_PORT = 8766


class AppConfig(BaseModel):
    name: str = "Max Trading Bot"
    version: str = "1.0.0"
    trading_mode: TradingMode = TradingMode.SHADOW_ONLY
    database_path: str = "data/bot/trading.db"
    kill_switch_path: str = "data/bot/kill_switch.json"
    snapshots_dir: str = "data/bot/models"
    host: str = "127.0.0.1"
    port: Literal[8766] = API_PORT


class InstrumentsConfig(BaseModel):
    symbols: list[Literal["XAUUSD"]] = Field(default_factory=lambda: ["XAUUSD"],min_length=1,max_length=1)
    symbol_suffix: str = ""
    primary_timeframe: Literal["M1"] = "M1"
    confirm_timeframe: Literal["M5"] = "M5"
    order_ttl_ms: int = Field(default=1500, ge=250, le=5000)
    magic_number: Literal[20261201] = MAGIC


class RiskConfig(BaseModel):
    risk_per_trade_pct: float = 0.50
    min_risk_pct: float = 0.20
    max_risk_pct: float = 1.00
    half_kelly_enabled: bool = True
    max_daily_drawdown_pct: float = 3.00
    max_concurrent_positions: int = 3
    max_usd_correlated_positions: int = 2
    max_spread_atr_ratio: float = 0.30
    max_cost_to_risk_ratio: float = 0.18  # block trade if (spread + commission) > 18% of SL risk
    consecutive_loss_limit: int = 3
    consecutive_loss_cooldown_min: int = 15
    min_rr_ratio: float = 1.25


class ShieldsConfig(BaseModel):
    rollover_blackout_enabled: bool = True
    rollover_start_utc: str = "21:50"
    rollover_end_utc: str = "23:10"
    news_blackout_enabled: bool = True
    news_file: str = "config/news_blackout.json"
    news_buffer_minutes: int = 15
    spread_anomaly_multiplier: float = 2.5
    shock_bar_atr_multiplier: float = 3.0
    shock_cooldown_minutes: int = 10
    friday_flatten_enabled: bool = True
    friday_flatten_utc: str = "20:45"
    preferred_sessions_only: bool = False  # legacy: true = session filter "on" (see FiltersConfig)


class MLConfig(BaseModel):
    min_probability: float = Field(default=0.56, ge=0.50, le=0.80)
    min_train_samples: int = Field(default=600, ge=600)
    min_test_trades: int = Field(default=20, ge=20)
    embargo_sec: int = Field(default=300, ge=60)
    forward_min_trades: int = Field(default=15, ge=15)
    min_profit_factor: float = Field(default=1.20, ge=1.20)
    training_interval_minutes: int = Field(default=1440, ge=1440)
    lookback_days: int = Field(default=28, ge=28, le=28)
    min_new_paper_trades: int = Field(default=20, ge=20)
    oos_max_drawdown_pct: float = 3.0
    monte_carlo_iterations: int = 1000
    monte_carlo_p95_max_dd_pct: float = 4.5
    monte_carlo_max_ruin_probability: float = .01
    shadow_min_profit_factor: float = 1.15
    rollback_live_dd_pct: float = 1.5
    min_oos_brier_gain: float = .005


class ExitConfig(BaseModel):
    """Profit protection for the existing system (MT5 positions + 'existing' paper book)."""

    be_at_r: float = 0.85  # move SL to breakeven (+ spread + commission) once trade reaches +0.85R
    be_offset_r: float = 0.08
    trail_start_r: float = 1.25
    trail_dist_r: float = 0.55


class PaperConfig(BaseModel):
    """Exclusive paper categories share one account; one setup has one selected category."""

    enabled: bool = True
    start_equity: float = 10000.0
    max_hold_min: int = 240
    # Broker costs for paper trades. None = automatic: learned from your closed MT5 trades,
    # or the symbol default until there are any. A number = manual override for every symbol.
    commission_per_lot: float | None = None  # round trip, account currency per 1.0 lot
    slippage_points: float | None = None  # per fill, against you, on entry and on exit


class FiltersConfig(BaseModel):
    """Direction and session filters (see backend/engine/filters.py).

    "off" never blocks, "on" always blocks, "auto" blocks only after the No Veto paper book
    shows those setups do clearly worse than the rest."""

    htf_mode: Literal["off", "on", "auto"] = "auto"
    htf_timeframe: Literal["M15", "H1", "BOTH"] = "BOTH"
    trend_strategies_require_htf: bool = False
    block_breakout_in_ranging: bool = False
    session_mode: Literal["off", "on", "auto"] = "auto"
    blocked_sessions: list[str] = Field(default_factory=lambda: ["asia", "late"])  # used by "on"
    # M15 Ichimoku checklist (price vs cloud, Tenkan vs Kijun, Chikou, price vs Kijun, future cloud):
    # each +1 with the trade / -1 against; "against" = the sum is -ichimoku_threshold or lower.
    ichimoku_mode: Literal["off", "on", "auto"] = "auto"
    ichimoku_threshold: Literal[2, 3, 4] = 3
    min_samples: int = 30


class TradingConfig(BaseModel):
    model_config = {"extra": "forbid"}
    app: AppConfig = Field(default_factory=AppConfig)
    instruments: InstrumentsConfig = Field(default_factory=InstrumentsConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    shields: ShieldsConfig = Field(default_factory=ShieldsConfig)
    ml: MLConfig = Field(default_factory=MLConfig)
    strategies: dict[str, dict[str, Any]] = Field(default_factory=dict)
    exits: ExitConfig = Field(default_factory=ExitConfig)
    paper: PaperConfig = Field(default_factory=PaperConfig)
    filters: FiltersConfig = Field(default_factory=FiltersConfig)


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env.bot", env_prefix="MAXBOT_", extra="ignore")
    bridge_auth_token: str = ""
    control_api_token: str = ""
    allow_live_trading: bool = False
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=API_PORT,ge=API_PORT,le=API_PORT)


LOCAL_CONFIG_PATH = Path("config/bot.local.yaml")


def _deep_merge(base, over):
    out = copy.deepcopy(base)
    for key, value in over.items():
        out[key] = _deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_trading_config(config_path="config/default.yaml", local_path=LOCAL_CONFIG_PATH) -> TradingConfig:
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    if local_path and Path(local_path).exists():
        local = yaml.safe_load(Path(local_path).read_text(encoding="utf-8")) or {}
        local.pop("app", None)
        local.pop("instruments", None)
        raw = _deep_merge(raw, local)
    config = TradingConfig.model_validate(raw or {})
    config.app.trading_mode = TradingMode.SHADOW_ONLY
    return config


def save_local_config(section, values, local_path=LOCAL_CONFIG_PATH):
    if section not in {"risk", "shields", "exits", "paper", "filters", "ml"}:
        raise ValueError("Unsupported local configuration section")
    path = Path(local_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    data = data or {}
    data[section] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    tmp.replace(path)


def config_fingerprint(config: TradingConfig) -> str:
    data = config.model_dump(mode="json", exclude={"app"})
    data["paper"].pop("start_equity",None)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def get_nested_value(data, dotted_path):
    for key in dotted_path.split("."):
        data = data[key]
    return data


def set_nested_value(data, dotted_path, value):
    out = copy.deepcopy(data)
    cur = out
    parts = dotted_path.split(".")
    for key in parts[:-1]:
        cur = cur.setdefault(key, {})
    cur[parts[-1]] = value
    return out
