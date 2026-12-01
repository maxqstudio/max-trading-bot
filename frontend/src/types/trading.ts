export interface Bar {
  symbol: string;
  timeframe: string;
  timestamp: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  spread_points: number;
}


export interface RadarSymbol {
  symbol: string;
  digits: number;
  point: number;
  bid: number;
  ask: number;
  spread_points: number;
  spread_atr_pct: number;
  regime: string;
  readiness: number;
  buy_pressure: number;
  shield: string;
  ichi_m15?: number;
  bars: Bar[];
}

export interface AccountState {
  balance: number;
  equity: number;
  margin: number;
  free_margin: number;
  day_start_equity: number;
  daily_pnl: number;
  daily_dd_pct: number;
  currency: string;
  is_demo: boolean;
}

export interface LivePosition {
  ticket: number;
  client_order_id: string;
  symbol: string;
  side: 'BUY' | 'SELL';
  volume: number;
  open_price: number;
  current_price: number;
  sl: number;
  tp: number;
  profit: number;
  strategy_id: string;
  regime: string;
  ml_confidence: number | null;
  exit_action: string;
  mae_r: number;
  mfe_r: number;
  initial_risk_price: number;
  bars_held: number;
}

export interface DecisionEvent {
  id: string;
  timestamp_ms: number;
  symbol: string;
  category: 'EXEC' | 'AI' | 'BLOCK' | 'RISK';
  tag: string;
  strategy_id: string;
  side: string;
  message: string;
  latency_ms: number;
  metadata?: { pnl?: number; pnl_r?: number } & Record<string, unknown>;
}

export interface BacktestMetrics {
  total_trades: number;
  win_rate: number;
  profit_factor: number;
  sharpe_ratio: number;
  expectancy_r: number;
  max_drawdown_pct: number;
  net_return_pct: number;
  avg_mae_r: number;
  avg_mfe_r: number;
  mc_p95_dd_pct: number;
  mc_ruin_prob: number;
}

export interface ParameterPatch {
  path: string;
  old_value: number;
  new_value: number;
  rationale: string;
}




export interface EquityPoint {
  timestamp_ms: number;
  champion_equity: number;
  shadow_equity: number;
  daily_dd_pct: number;
  event_label: string;
}

export interface LiveStateSnapshot {
  version: string;
  ml?: { role: string; trained: boolean };
  server_time_ms: number;
  trading_mode: string;
  model_id: string;
  paused: boolean;
  killed: boolean;
  bridge_connected: boolean;
  bridge_stale_sec: number;
  bridge_latency_ms: number;
  ticks_per_sec: number;
  scans_count: number;
  active_thought: string;
  account: AccountState;
  shadow_equity: number;
  radar: RadarSymbol[];
  positions: LivePosition[];
  decisions: DecisionEvent[];
  manual_shield_override: boolean;
  equity_curve?: EquityPoint[];
  kill_reason?: string;
  live_trading_enabled?: boolean;
  entry_block_reason?: string | null;
  paper?: PaperBook;
  hard_guard?: {
    ea_version?: string;
    synced?: boolean;
    hard_max_daily_dd_pct?: number;
    hard_max_lot?: number;
    hard_max_positions?: number;
    heartbeat_timeout_sec?: number;
    order_ttl_ms?: number;
  };
}

export interface PaperPosition {
  book?: 'RAW' | 'ML';
  label?: string;
  symbol: string;
  side: 'BUY' | 'SELL';
  volume: number;
  entry_price: number;
  current_price: number;
  sl: number;
  tp: number;
  strategy_id: string;
  profit: number;
  open_time: number;
}

export interface PaperBook {
  equity: number;
  positions: PaperPosition[];
  books?: Record<string, { label: string; equity: number; positions: PaperPosition[]; trades: number; wins: number; net_pnl: number; profit_factor: number; pnl_r: number; model_id: string | null }>;
  start_equity?: number;
  run_id?: string;
}


export interface SymbolBrief {
  bias: 'LONG_ONLY' | 'SHORT_ONLY' | 'BOTH' | 'FLAT';
  risk_multiplier: number;
  avoid_strategies: string[];
  note: string;
}



export interface TradeRecord {
  execution_origin?: string;
  mode_label?: string;
  trade_id: string;
  ticket: number;
  is_shadow: boolean;
  version_id: string;
  symbol: string;
  strategy_id: string;
  regime: string;
  side: 'BUY' | 'SELL';
  volume: number;
  entry_price: number;
  exit_price: number;
  pnl_money: number;
  pnl_r: number;
  mae_r: number;
  mfe_r: number;
  spread_at_entry: number;
  slippage_points: number;
  commission: number;
  ml_confidence: number | null;
  exit_reason: string;
  open_time: number;
  close_time: number;
}
