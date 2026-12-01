import { useEffect, useState } from 'react';
import { api } from '../api/client';

export const BrainView = ({ symbols: _symbols }: { symbols: string[] }) => {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  const [fresh, setFresh] = useState(false);
  useEffect(() => {
    let alive = true;
    const load = async () => {
      try { const value = await api.getMl(); if (alive) { setData(value); setFresh(true); setError(''); } }
      catch (e) { if (alive) { setError((e as Error).message); setFresh(false); } }
    };
    void load();
    const timer = window.setInterval(load, 5000);
    return () => { alive = false; window.clearInterval(timer); };
  }, []);
  const run = async (action: () => Promise<unknown>) => {
    if (pending) return;
    setPending(true);
    try { setError(''); await action(); setData(await api.getMl()); setFresh(true); }
    catch (e) { setError((e as Error).message); setFresh(false); }
    finally { setPending(false); }
  };
  return <CalibrationPanel data={data} error={error} pending={pending} fresh={fresh} run={run} />;
};

const dateTime = (seconds: number | null | undefined) => seconds
  ? new Date(seconds * 1000).toLocaleString() : 'Not recorded';

export const CalibrationPanel = ({ data, error = '', pending = false, fresh = true, run }: {
  data: any; error?: string; pending?: boolean; fresh?: boolean;
  run: (action: () => Promise<unknown>) => Promise<void>;
}) => {
  const report = data?.calibration?.result;
  const candidate = report?.offline_passed ? report.model_id : null;
  const training = data?.training;
  const busy = training?.status === 'TRAINING';
  const canTrain = fresh && (training?.can_train === true || training?.can_prepare === true) && !busy && !pending;
  const history = data?.history_window?.find((row: any) => row.symbol === 'XAUUSD');
  const totalHistory = data?.coverage?.find((row: any) => row.symbol === 'XAUUSD');
  const progress = training?.required_samples > 0
    ? Math.min(100, 100 * training.samples / training.required_samples) : 0;
  const collecting = training?.killed ? 'Kill switch active' : training?.paused ? 'Paper entries paused'
    : training?.paper_enabled === false ? 'Paper disabled' : !training?.bridge_connected ? 'Waiting for MT5 bridge'
      : 'Waiting for deterministic setups and closed trades';
  return <div className="cockpit-card rounded-lg p-3.5 space-y-3">
    <h2 className="text-sm font-bold">CatBoost · Data & training</h2>
    <div role="status" className="text-sm font-semibold">
      {!fresh ? 'Training status unavailable' : !training ? 'Loading training readiness'
        : busy ? (training.phase === 'REPLAY' ? 'Replaying historical Raw decisions' : 'Training in progress')
          : training.can_prepare ? '28-day history ready for Raw replay' : training.can_train ? 'Ready for training checks' : 'Waiting for history or Raw trades'}
    </div>
    {data && !training && <p className="text-xs text-[#F59E0B]">Restart the backend to load the updated training status.</p>}
    {training && <>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
        <div className="cockpit-sub rounded p-3 space-y-1">
          <b>1. Gold M1 history · last 28 days</b>
          <p>{(history?.bars ?? 0).toLocaleString()} candles stored in this window · {(totalHistory?.bars ?? 0).toLocaleString()} total</p>
          {history && <p className="text-[#8A9BB5]">Stored bar timestamps: {dateTime(history.first_timestamp)} → {dateTime(history.last_timestamp)}</p>}
          <p className="text-[#8A9BB5]">Stored candles do not confirm complete coverage; gaps have not been verified.</p>
        </div>
        <div className="cockpit-sub rounded p-3 space-y-1">
          <b>2. Raw training outcomes · last 28 days</b>
          <p>{training.samples.toLocaleString()} / {training.required_samples.toLocaleString()} minimum samples</p>
          <div role="progressbar" aria-label="Raw training samples" aria-valuemin={0} aria-valuemax={training.required_samples}
            aria-valuenow={Math.min(training.samples, training.required_samples)} className="h-1.5 rounded bg-[#1F2D45] overflow-hidden">
            <div className="h-full bg-[#3B82F6]" style={{ width: `${progress}%` }} />
          </div>
          <p className="text-[#8A9BB5]">{training.independent_entries} / {training.required_independent_entries} independent entry times</p>
          <p className="text-[#8A9BB5]">Source: {training.dataset_source === 'DETERMINISTIC_RAW_REPLAY' ? 'Historical deterministic Raw replay' : 'Closed Raw Only paper trades'} · Paper: {collecting}</p>
        </div>
      </div>
      {!training.historical_replay_available && <p className="text-xs text-[#F59E0B]">Restart the backend to enable historical Raw replay. Historical candles are not training samples until replay produces closed outcomes.</p>}
      {training.historical_replay_available && <p className="text-xs text-[#8A9BB5]">Daily and manual training replay the last 28 days with the existing deterministic rules. Replay outcomes are separate from live paper and cannot satisfy forward promotion evidence.</p>}
      {busy && training.progress && <p role="status" className="text-xs mono">Replay: {training.progress.processed.toLocaleString()} / {training.progress.total.toLocaleString()} bars · {training.progress.closed_trades} closed Raw outcomes</p>}
      {training.replay?.assumptions && <p className="text-xs text-[#F59E0B]">Replay assumptions: {training.replay.assumptions}</p>}
      {training.replay && <p className="text-xs text-[#8A9BB5]">Last replay window: {dateTime(training.replay.cutoff)} → {dateTime(training.replay.through)} · {training.replay.open_positions_excluded} unclosed positions excluded</p>}
      {training.replay?.training_samples != null && <p className="text-xs text-[#8A9BB5]">Training dataset: {training.replay.replay_samples} replay + {training.replay.paper_samples} closed Raw paper outcomes · overlapping replay labels excluded</p>}
      <p className="text-xs">{training.reason}</p>
    </>}
    <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
      <div>Champion: <b>{data?.selection?.champion_id || 'None'}</b></div>
      <div>Benchmark: <b>{data?.selection?.champion_id || 'Deterministic Raw Only'}</b></div>
      <div>Last attempt: <b>{data?.calibration?.status ?? 'No attempt recorded'}</b></div>
    </div>
    {!data?.selection?.champion_id && <p className="text-xs text-[#8A9BB5]">Raw Only runs deterministically. {data?.selection?.challenger_id ? 'Raw + ML is evaluating the initial candidate before promotion.' : 'Raw + ML waits for a validated candidate; no ML filter is active yet.'}</p>}
    {training?.last_started_at && <p className="text-xs text-[#8A9BB5]">Last started: {dateTime(training.last_started_at)} · Finished: {training.last_finished_at ? dateTime(training.last_finished_at) : busy ? 'Running' : 'Not recorded'}</p>}
    {(report?.reason || data?.calibration?.reason) && <p className="text-xs text-[#F59E0B]">Last attempt result: {data?.calibration?.status === 'ERROR' ? data.calibration.reason : report?.reason}</p>}
    <p className="text-xs">Challenger: <span className="mono">{data?.selection?.challenger_id || 'None'}</span> · {data?.selection?.candidate_status || 'Waiting for training'}</p>
    <p className="text-xs text-[#8A9BB5]">Daily training check · trailing 28 days · insufficient history or outcomes stays on hold. Meeting the sample minimum still requires temporal validation, OOS, Monte Carlo and forward acceptance.</p>
    <div className="flex flex-wrap gap-2 text-xs">
      {canTrain && <button className="cockpit-sub rounded px-3 py-2 cursor-pointer" onClick={() => void run(api.calibrateMl)}>{training.can_prepare ? 'Replay & train · last 28 days' : 'Train now · last 28 days'}</button>}
      {(busy || pending) && <span role="status" className="text-[#8A9BB5]">{busy ? 'Training running — the result will update automatically' : 'Submitting request…'}</span>}
      {fresh && candidate && candidate !== data?.selection?.challenger_id && <button disabled={pending || busy} className="cockpit-sub rounded px-3 py-2 cursor-pointer disabled:opacity-50" onClick={() => void run(() => api.loadMl(candidate))}>Start challenger forward test</button>}
      {fresh && data?.selection?.challenger_id && <button disabled={pending || busy} className="cockpit-sub rounded px-3 py-2 cursor-pointer disabled:opacity-50" onClick={() => {
        if (window.confirm('Promote the challenger only if all existing gates pass and it beats the current champion, or Raw Only when there is no champion?')) void run(api.approveMl);
      }}>Promote challenger</button>}
    </div>
    {error && <p role="alert" className="text-xs text-[#EF4444]">{error}</p>}
    {data?.selection?.forward && <div className="text-xs mono space-y-1">
      <div>Forward: {data.selection.forward.status} · {data.selection.forward.candidate.trades}/{data.gates?.forward_min_trades ?? 15} trades · PF {data.selection.forward.candidate.profit_factor.toFixed(2)}</div>
      <div>Challenger {data.selection.forward.candidate.net_r.toFixed(3)}R · Benchmark {data.selection.forward.benchmark.net_r.toFixed(3)}R</div>
      {data.selection.forward.reason && <div className="text-[#F59E0B]">{data.selection.forward.reason}</div>}
    </div>}
    {report?.folds && <div className="overflow-x-auto"><table className="w-full text-xs text-left mono">
      <thead><tr><th className="py-2">Window</th><th>Trades</th><th>Net R</th><th>PF</th><th>Gate</th></tr></thead>
      <tbody>{report.folds.map((f: any, i: number) => <tr key={f.start} className="border-t border-[#1F2D45]">
        <td className="py-2">{i + 1}</td><td>{f.catboost.trades}</td><td>{f.catboost.net_r.toFixed(2)}</td><td>{f.catboost.profit_factor.toFixed(2)}</td><td>{f.passed ? 'PASS' : 'HOLD'}</td>
      </tr>)}</tbody>
    </table></div>}
  </div>;
};
