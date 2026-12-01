import type { PaperBook } from '../types/trading';

export const PaperCompare = ({ paper }: { paper?: PaperBook }) => <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
  {(['RAW', 'ML'] as const).map(name => {
    const book = paper?.books?.[name];
    return <div key={name} className="cockpit-card rounded-lg p-3.5 space-y-2 text-xs">
      <div className="flex justify-between font-bold"><span>{name === 'RAW' ? 'Raw Only · training source' : 'Raw + ML · comparison'}</span><span className="mono">${book?.equity.toFixed(2) ?? '—'}</span></div>
      <div className="flex flex-wrap justify-between gap-2 mono text-[#8A9BB5]">
        <span>Trades {book?.trades ?? 0}</span><span>Wins {book?.wins ?? 0}</span>
        <span>Net ${book?.net_pnl.toFixed(2) ?? '0.00'}</span><span>PF {book?.profit_factor.toFixed(2) ?? '0.00'}</span>
      </div>
      {name === 'ML' && <div className="text-[#8A9BB5] mono">{book?.model_id || 'Waiting for a validated ML candidate; no champion yet'}</div>}
    </div>;
  })}
</div>;
