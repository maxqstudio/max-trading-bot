import React from 'react';
import { Cable, Lock, Cpu } from 'lucide-react';
import type { LiveStateSnapshot } from '../types/trading';
import { human } from '../labels';

export const LiveStatusStrip: React.FC<{ state: LiveStateSnapshot | null }> = ({ state }) => (
  <div className="bg-[#0E1522] border-b border-[#1F2D45] px-3.5 py-2 flex flex-wrap items-center gap-3 text-xs">
    <span className="flex items-center gap-1"><Cable className="w-3.5 h-3.5" /> MT5: {state?.bridge_connected ? 'Connected' : 'Waiting'}</span>
    <span className="flex items-center gap-1"><Lock className="w-3.5 h-3.5" /> {state?.trading_mode === 'SHADOW_ONLY'
      ? `Paper: ${state.killed ? 'Kill switch active' : state.paused ? 'Paused' : 'Deterministic Raw'}`
      : `Execution: ${human(state?.entry_block_reason || state?.trading_mode || 'Waiting')}`}</span>
    <span className="flex items-center gap-1"><Cpu className="w-3.5 h-3.5" /> CatBoost: {state?.ml?.role || 'EMPTY'}</span>
    <span className="text-[#8A9BB5]">{state?.active_thought || 'Waiting for M1 bars'}</span>
  </div>
);
