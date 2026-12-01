import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { BrokerCostsCard } from './BrokerCostsCard';
import { FiltersCard } from './FiltersCard';

export const SetupView = ({ onToast }: { onToast: (text: string) => void }) => {
  const [setup, setSetup] = useState<any>(null);
  const [capital, setCapital] = useState(10000);
  const [savingCapital, setSavingCapital] = useState(false);
  useEffect(() => { api.getSetup().then(s => { setSetup(s); setCapital(s.paper_start_equity); }).catch(e => onToast(e.message)); }, []);
  if (!setup) return <div className="text-xs text-[#8A9BB5]">Loading setup…</div>;
  return <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
    <div className="space-y-3 text-xs">
      <form className="cockpit-card rounded-lg p-3.5 space-y-2" onSubmit={async e => {
        e.preventDefault();
        if (!window.confirm(`Restart both virtual paper books at $${capital}? Open paper positions will be discarded. Closed Raw training history is kept.`)) return;
        setSavingCapital(true);
        try { await api.savePaperCapital(capital); setSetup((s: any) => ({ ...s, paper_start_equity: capital })); onToast('Both paper books restarted; Raw training history retained'); }
        catch (error) { onToast((error as Error).message); }
        finally { setSavingCapital(false); }
      }}>
        <h3 className="font-bold uppercase tracking-wider">Paper capital</h3>
        <label className="flex items-center gap-2">USD
          <input aria-label="Paper capital in USD" type="number" min={1} max={1000000000} step="0.01" value={capital} onChange={e => setCapital(Number(e.target.value))} className="cockpit-sub rounded px-2 py-1 mono" />
        </label>
        <p className="text-[#8A9BB5]">The same starting capital is used for Raw Only and Raw + ML. Broker lot limits and the existing risk rules still apply.</p>
        <button disabled={savingCapital || capital < 1} className="cockpit-sub rounded px-3 py-2 cursor-pointer disabled:opacity-50">{savingCapital ? 'Saving…' : 'Apply & restart paper'}</button>
      </form>
      <div className="cockpit-card rounded-lg p-3.5 space-y-2">
        <h3 className="font-bold uppercase tracking-wider">MetaTrader 5</h3>
        <div>Status EA: {setup.mt5.bridge_connected ? 'CONNECTED' : 'not connected'}</div>
        <div>Account: {setup.mt5.account_is_demo ? 'DEMO' : 'REAL'} · {setup.mt5.account_currency}</div>
        <div>Markets: {setup.mt5.symbols.join(', ')}</div>
        <div>Bridge URL: {setup.mt5.bridge_url}</div>
      </div>
      <BrokerCostsCard costs={setup.costs} onSaved={costs => setSetup((s: any) => ({ ...s, costs }))} onToast={onToast} />
    </div>
    <FiltersCard view={setup.filters} onSaved={filters => setSetup((s: any) => ({ ...s, filters }))} onToast={onToast} />
  </div>;
};
