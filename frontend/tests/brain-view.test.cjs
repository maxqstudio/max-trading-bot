const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');

// Render the actual TSX component in memory; no browser, server, API or robot is started.
const source = fs.readFileSync(path.join(__dirname, '../src/components/BrainView.tsx'), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: {
  module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX,
} }).outputText;
const context = { exports: {}, require: name => name === '../api/client' ? { api: {} } : require(name) };
vm.runInNewContext(compiled, context);
const { CalibrationPanel } = context.exports;
const initial = {
  training: { can_train: false, status: 'WAITING_SAMPLES', samples: 0, required_samples: 1800,
    independent_entries: 0, required_independent_entries: 100, historical_replay_available: false,
    bridge_connected: true, paper_enabled: true, reason: 'Waiting for closed Raw Only trades' },
  calibration: { paper_trades: 999, status: 'HOLD', result: { reason: 'Previous attempt had insufficient data' } },
  history_window: [{ symbol: 'XAUUSD', bars: 27000 }], coverage: [{ symbol: 'XAUUSD', bars: 40322 }],
};
const render = (data, props = {}) => renderToStaticMarkup(React.createElement(CalibrationPanel, {
  data, run: async () => {}, ...props,
}));

test('empty Raw data hides manual training and explains candles versus trades', () => {
  const html = render(initial);
  assert.doesNotMatch(html, /<button[^>]*>Train now/);
  assert.match(html, /Waiting for history or Raw trades/);
  assert.match(html, /Historical candles are not training samples until replay produces closed outcomes/);
  assert.match(html, /0 \/ 1,800 minimum samples/);
  assert.doesNotMatch(html, /999/);
  assert.match(html, /27,000 candles/);
  assert.match(html, /Raw \+ ML waits for a validated candidate/);
});

test('manual training is available when the backend reports readiness', () => {
  const data = { ...initial, training: { ...initial.training, can_train: true, status: 'READY' } };
  assert.match(render(data), /<button[^>]*>Train now/);
});

test('running or pending training hides the duplicate action', () => {
  const data = { ...initial, training: { ...initial.training, can_train: true, status: 'TRAINING' } };
  assert.doesNotMatch(render(data), /<button[^>]*>Train now/);
  assert.match(render(data), /Training in progress/);
  data.training.status = 'READY';
  assert.doesNotMatch(render(data, { pending: true }), /<button[^>]*>Train now/);
});

test('missing or stale backend readiness never exposes a training action', () => {
  const data = { ...initial, training: { ...initial.training, can_train: true, status: 'READY' } };
  assert.doesNotMatch(render(data, { fresh: false }), /<button[^>]*>Train now/);
  assert.doesNotMatch(render(null), /<button[^>]*>Train now/);
  assert.match(render({ ...initial, training: undefined }), /Restart the backend/);
});

test('paper collection blockers and last training errors are shown', () => {
  const data = { ...initial, training: { ...initial.training, paused: true },
    calibration: { status: 'ERROR', reason: 'Training failed to read samples' } };
  assert.match(render(data), /Paper entries paused/);
  assert.match(render(data), /Training failed to read samples/);
});

test('history can prepare Raw replay before any forward paper samples exist', () => {
  const data = { ...initial, training: { ...initial.training, historical_replay_available: true,
    can_prepare: true, phase: 'HISTORY' } };
  assert.match(render(data), /<button[^>]*>Replay &amp; train/);
  assert.match(render(data), /separate from live paper/);
  assert.doesNotMatch(render(data), /not implemented/);
});

test('paper status does not present broker model readiness as a Raw paper blocker', () => {
  const statusSource = fs.readFileSync(path.join(__dirname, '../src/components/LiveStatusStrip.tsx'), 'utf8');
  const code = ts.transpileModule(statusSource, { compilerOptions: {
    module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX,
  } }).outputText;
  const scope = { exports: {}, require: name => name === '../labels' ? { human: x => x } : require(name) };
  vm.runInNewContext(code, scope);
  const html = renderToStaticMarkup(React.createElement(scope.exports.LiveStatusStrip, {
    state: { trading_mode: 'SHADOW_ONLY', bridge_connected: true, entry_block_reason: 'ML_MODEL_NOT_READY' },
  }));
  assert.match(html, /Paper: Deterministic Raw/);
  assert.doesNotMatch(html, /ML_MODEL_NOT_READY/);
});
