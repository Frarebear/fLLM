// Tests for the pure logic of the Monitor page (monitor.js, the @pure block): the hint rules on
// both sides of their thresholds, the models list with today's fallback, the machine grouping,
// the bounded ring and the unavailable reasons. The page half (polling, hiding) is proven by the
// browser check of the Studio and by the native window test, which share the recorded snapshot.
// Run from the repository root:  node rust/engine/src/webui/tests/monitor.test.js
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const src = fs.readFileSync(path.join(__dirname, '..', 'monitor.js'), 'utf8');
const begin = src.indexOf('// @pure-begin');
const end = src.indexOf('// @pure-end');
assert(begin >= 0 && end > begin, 'pure block markers not found in monitor.js');
const trStub = (key, ...vals) => vals.reduce((s, v, i) => s.split(`{${i}}`).join(String(v)), key);
// the lookup of a German page: only a key as it stands in the catalogue is translated
const german = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'i18n', 'de.json'), 'utf8'));
let lang = null;
const tr0 = (key, ...vals) => trStub(lang ? lang[key] ?? key : key, ...vals);
const L = new Function('tr', 'groupN', 'bytesText', `${src.slice(begin, end)}\nreturn { monitorHints, MONITOR_HINTS, monitorUnavailable, monitorModels, monitorMachineLabel, monitorStoreNew, monitorStorePush, monitorStoreBuckets, monitorBucketAvg, monitorBucketWidth, monitorSeriesValue, monitorFixed1, monitorSecondsText, monitorFinishReasonWord, monitorGpuTitle, monitorGpuSorted, monitorGpuSortValue, monitorHoverFraction, monitorHoverText, MONITOR_CHART_PAD, monitorCardColor, monitorGpuTitleAt, monitorChartTitle, monitorHintText };`)(tr0, String, (b) => `${b} B`);

let n = 0;
const test = (name, fn) => { fn(); n++; console.log(`ok - ${name}`); };

function base() {
  return {
    telemetry_version: 1, sampled_at: 1000, hostname: 'bench-box',
    gpus: [{ index: 0, vendor: 'nvidia', name: 'Test Card', utilisation_percent: 87,
             memory_used_bytes: 12000000000, memory_total_bytes: 25769803776,
             temperature_c: 71, power_w: 231.5, power_limit_w: 450,
             clock_mhz: 2610, clock_mhz_max: 2800, pcie_generation: 4, pcie_width: 16, unavailable: [] }],
    cpu: { utilisation_percent: 42, process_percent: 310, classes: [], unavailable: [] },
    memory: { total_bytes: 16000000000, available_bytes: 9000000000, used_bytes: 7000000000, unavailable: [] },
    engine: {
      model: 'tiny', loaded_model: 'tiny', requests_running: 1, requests_waiting: 0,
      generated_tokens_per_s: 12.3, prompt_tokens_per_s: 40,
      models: [{ id: 'tiny', requests_running: 1, requests_waiting: 0 }],
      placement: { layers_total: 32, layers_on_card: 32, layers_on_cpu: 0, whole_model_on_cpu: false },
    },
  };
}

test('the shared hint cases (desktop/native/tests/fixtures/monitor_hint_cases.json) hold here too', () => {
  const fs2 = require('fs');
  const path2 = require('path');
  const fixture = (name) => {
    for (let depth = 1; depth <= 6; depth++) { const up = Array(depth).fill('..');
      const cand = path2.join(__dirname, ...up, 'desktop', 'native', 'tests', 'fixtures', name);
      if (fs2.existsSync(cand)) return cand;
    }
    throw new Error(`fixture ${name} not found from ${__dirname}`);
  };
  const table = JSON.parse(fs2.readFileSync(fixture('monitor_hint_cases.json'), 'utf8'));
  const baseSnap = JSON.parse(fs2.readFileSync(fixture('monitor_snapshot.json'), 'utf8'));
  const setPath = (obj, dotted, value) => {
    const parts = dotted.split('.');
    let cur = obj;
    for (const part of parts.slice(0, -1)) cur = cur[/^\d+$/.test(part) ? Number(part) : part];
    const last = parts[parts.length - 1];
    cur[/^\d+$/.test(last) ? Number(last) : last] = value;
  };
  for (const c of table.cases) {
    const s = JSON.parse(JSON.stringify(baseSnap));
    for (const [path, value] of Object.entries(c.set)) setPath(s, path, value);
    const hs = L.monitorHints(s);
    for (const id of c.fire) assert.ok(hs.some((h) => h.id === id), `${c.name}: ${id} must fire, got ${JSON.stringify(hs)}`);
    for (const id of c.quiet) assert.ok(!hs.some((h) => h.id === id), `${c.name}: ${id} must stay quiet, got ${JSON.stringify(hs)}`);
  }
});

test('a missing reading fires nothing and explains itself', () => {
  const s = base();
  s.gpus[0].memory_used_bytes = null;
  s.gpus[0].memory_total_bytes = null;
  s.gpus[0].temperature_c = null;
  s.gpus[0].temperature_c_unavailable = 'the temperature sensor did not answer';
  s.engine.requests_waiting = null;
  const hs = L.monitorHints(s);
  assert.ok(!hs.some((h) => h.id === 'card-memory' || h.id === 'queue'), JSON.stringify(hs));
  assert.strictEqual(L.monitorUnavailable(s.gpus[0], 'temperature_c'), 'the temperature sensor did not answer');
  assert.strictEqual(L.monitorUnavailable(s.gpus[0], 'power_w'), null); // present value: no reason
  s.gpus[0].power_w = null;
  s.gpus[0].unavailable = ['power_w: NVML returned a driver error'];
  assert.ok(L.monitorUnavailable(s.gpus[0], 'power_w').includes('NVML'));
});

test('the models list is read with a fallback to today\u2019s single model', () => {
  const s = base();
  assert.strictEqual(L.monitorModels(s.engine).length, 1);
  assert.strictEqual(L.monitorModels(s.engine)[0].id, 'tiny');
  delete s.engine.models;
  const fb = L.monitorModels(s.engine);
  assert.strictEqual(fb.length, 1);
  assert.strictEqual(fb[0].id, 'tiny');
  s.engine.models = [{ id: 'a' }, { id: 'b' }, { id: 'c' }];
  assert.strictEqual(L.monitorModels(s.engine).length, 3);
});

test('the machine label names the node of a parallel group', () => {
  const s = base();
  assert.strictEqual(L.monitorMachineLabel(s), 'bench-box');
  s.engine.parallel = { nnodes: 2, node_rank: 1 };
  assert.ok(L.monitorMachineLabel(s).includes('2/2'));
  delete s.hostname;
  assert.ok(L.monitorMachineLabel(s).startsWith('this server'));
});

test('the bucket store folds by time, stays bounded, and keeps gaps', () => {
  const store = L.monitorStoreNew();
  const snapJson = (() => {
    const fs3 = require('fs'); const path3 = require('path');
    for (let depth = 1; depth <= 6; depth++) {
      const cand = path3.join(__dirname, ...Array(depth).fill('..'), 'desktop', 'native', 'tests', 'fixtures', 'monitor_snapshot.json');
      if (fs3.existsSync(cand)) return JSON.parse(fs3.readFileSync(cand, 'utf8'));
    }
    throw new Error('monitor_snapshot.json fixture not found');
  })();
  const s0 = JSON.parse(JSON.stringify(snapJson));
  for (let i = 0; i < 10000; i++) {
    const s = JSON.parse(JSON.stringify(s0));
    s.sampled_at = 1000 + i;
    s.gpus = Array.from({ length: 64 }, (_, k) => ({ ...s0.gpus[0], index: k }));
    L.monitorStorePush(store, s, 3600);
  }
  // Review 2 point 12: the fine store is capped at 720 buckets a series, the coarse
  // 30 s store keeps the full day (at most 2880), numbers only in both.
  for (const [key, entry] of store.byKey) {
    assert.ok(entry.length <= 720, `${key} holds ${entry.length} fine buckets (the cap)`);
    // numbers only: no snapshot trees survive in the store
    for (const b of entry) assert.deepStrictEqual(Object.keys(b).sort(), ['count', 'max', 'start', 'sum']);
  }
  for (const [key, entry] of store.coarseByKey) {
    assert.ok(entry.length <= 2881, `${key} holds ${entry.length} coarse buckets`);
  }
  // a 24 h range after 1 h pushes reads the coarse day copy, never empty
  assert.ok(L.monitorStoreBuckets(store, 'generated', 86400).length > 0, 'the day range starts from data');
  const before = [...store.byKey.values()].reduce((a, e) => a + e.reduce((x, b) => x + b.count, 0), 0);
  const stale = JSON.parse(JSON.stringify(s0));
  stale.sampled_at = 1;
  L.monitorStorePush(store, stale, 3600);
  const after = [...store.byKey.values()].reduce((a, e) => a + e.reduce((x, b) => x + b.count, 0), 0);
  assert.strictEqual(after, before, 'an old sample must not grow the buckets');
  // gaps: four buckets with a hole stay four buckets
  const hole = L.monitorStoreNew();
  for (const at of [1000, 1001, 1010, 1011]) {
    const s = JSON.parse(JSON.stringify(s0));
    s.sampled_at = at;
    L.monitorStorePush(hole, s, 300);
  }
  assert.strictEqual(L.monitorStoreBuckets(hole, 'generated', 300).length, 4);
  assert.strictEqual(L.monitorSeriesValue(s0, 'gpu', 0), 87);
  assert.strictEqual(L.monitorSeriesValue(s0, 'cpu', 0), 42);
});

test('fixed one decimal rounds ties away from zero', () => {
  assert.strictEqual(L.monitorFixed1(48.25), '48.3');
  assert.strictEqual(L.monitorFixed1(0.35), '0.4');
  assert.strictEqual(L.monitorSecondsText(0.35), '350.0 ms');
  assert.strictEqual(L.monitorSecondsText(0.0044), '4.4 ms');
  assert.strictEqual(L.monitorSecondsText(65), '1m 05s');
});

test('finish reasons read as words in both clients', () => {
  assert.strictEqual(L.monitorFinishReasonWord('stop'), 'finished normally');
  assert.strictEqual(L.monitorFinishReasonWord('length'), 'stopped at the token limit');
  assert.strictEqual(L.monitorFinishReasonWord('tool_calls'), 'ended with tool calls');
  assert.strictEqual(L.monitorFinishReasonWord('abort'), 'was cancelled');
  assert.strictEqual(L.monitorFinishReasonWord('mystery'), 'mystery');
});

test('64 cards sort by name, load and memory (the table order both clients draw)', () => {
  const cards = Array.from({ length: 64 }, (_, i) => ({
    index: i, name: i % 2 ? `Card ${String(64 - i).padStart(2, '0')}` : `Card ${String(64 - i).padStart(2, '0')}`,
    utilisation_percent: i, memory_used_bytes: i * 1000,
  }));
  const byLoad = L.monitorGpuSorted(cards, 'load');
  assert.strictEqual(byLoad.length, 64);
  assert.strictEqual(byLoad[0].i, 63); assert.strictEqual(byLoad[63].i, 0);
  const byMem = L.monitorGpuSorted(cards, 'memory');
  assert.strictEqual(byMem[0].i, 63);
  const byName = L.monitorGpuSorted(cards, 'name');
  assert.strictEqual(L.monitorGpuTitle(byName[0].card, byName[0].i).includes('Card 01'), true);
  assert.strictEqual(L.monitorGpuSortValue({ utilisation_percent: null }, 'load'), -Infinity);
  assert.strictEqual(L.monitorGpuTitle({ index: 3 }, 3).includes('#3'), true);
  assert.strictEqual(L.monitorMachineLabel(base(), true), 'this server');
});

test('the mouse and the curve agree at every width', () => {
  // A second of the range is drawn at pad + share * plot of 640 and stretched to the width.
  for (const width of [320, 640, 960, 1700]) {
    for (const share of [0, 0.25, 0.5, 1]) {
      const x = (L.MONITOR_CHART_PAD + share * (640 - 2 * L.MONITOR_CHART_PAD)) / 640 * width;
      assert.ok(Math.abs(L.monitorHoverFraction(x, width) - share) < 1e-9, `${width} ${share}`);
    }
  }
  assert.strictEqual(L.monitorHoverFraction(-50, 640), 0);
  assert.strictEqual(L.monitorHoverFraction(9999, 640), 1);
  assert.strictEqual(L.monitorHoverFraction(1, 0), 0);
});

test('the value under the mouse carries its unit and names every card', () => {
  const store = L.monitorStoreNew();
  for (let i = 0; i < 20; i++) {
    const s = base();
    s.sampled_at = 1000 + i;
    s.gpus.push({ ...s.gpus[0], index: 1, utilisation_percent: 13 });
    L.monitorStorePush(store, s, 300);
  }
  const at = (key, frac = 1) => L.monitorHoverText(store, key, frac, 300);
  assert.strictEqual(at('gpu0.util'), 'value: 87% (now)');
  assert.strictEqual(at('gpu0.util,gpu1.util'), 'value: #0 87% \u00b7 #1 13% (now)');
  assert.strictEqual(at('gpu0.power'), 'value: 231.5 W (now)');
  assert.strictEqual(at('gpu0.temp'), 'value: 71.0 \u00b0C (now)');
  assert.strictEqual(at('cpu'), 'value: 42% (now)');
  assert.strictEqual(at('generated'), 'value: 12.3 tok/s (now)');
  assert.strictEqual(at('gpu0.util', 0), '', 'before the first sample there is no value');
});

test('eight cards have eight colours, the same as in the desktop app', () => {
  assert.strictEqual(new Set(Array.from({ length: 8 }, (_, i) => L.monitorCardColor(i))).size, 8);
  assert.strictEqual(L.monitorCardColor(9), L.monitorCardColor(1));
  const app = fs.readFileSync(path.join(__dirname, '../../../../../desktop/native/src/monitor.rs'), 'utf8');
  const css = fs.readFileSync(path.join(__dirname, '..', 'refine.css'), 'utf8');
  for (const [name, rule] of [['LIGHT', ':root { --card-line-1'], ['DARK', 'html.dark { --card-line-1']]) {
    const hex = app.match(new RegExp(`const ${name}: \\[u32; 7\\] = \\[([^\\]]+)\\]`))[1].split(',').map((c) => c.trim().replace('0x', '#'));
    const line = css.split('\n').find((l) => l.startsWith(rule));
    assert.deepStrictEqual([...line.matchAll(/--card-line-\d: (#[0-9a-f]{6})/g)].map((m) => m[1]), hex, name);
  }
});

test('every title of a card, a row and a curve is in the catalogue', () => {
  // the titles go through tr() inside the helpers, so the scan for tr('...') does not see them
  const en = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'i18n', 'en.json'), 'utf8'));
  const titles = [...src.matchAll(/(?:cardHtml|rowHtml)\((?:'([^']*)'|"([^"]*)")/g)].map((m) => m[1] ?? m[2]);
  assert.ok(titles.length > 25, `found ${titles.length}`);
  for (const key of ['generated', 'prompt', 'waiting', 'cpu', 'memory', 'disk', 'kv', 'gpu0.util', 'gpu0.mem', 'gpu0.power', 'gpu0.temp']) titles.push(L.monitorChartTitle(key));
  assert.deepStrictEqual(titles.filter((t) => !(t in en)), []);
  assert.strictEqual(new Set(titles.slice(-11)).size, 10, 'only the two memory curves share a title');
});

test('equal cards are numbered, a missing peak clock is no 0 MHz', () => {
  const s = base();
  Object.assign(s.gpus[0], { throttle_reasons: ['thermal_slowdown'], clock_mhz: 2100, clock_mhz_max: null });
  assert.strictEqual(L.monitorGpuTitleAt(s.gpus, 0), 'Test Card (nvidia)');
  s.gpus.unshift({ ...s.gpus[0], throttle_reasons: [] });
  assert.strictEqual(L.monitorGpuTitleAt(s.gpus, 1), 'Test Card (nvidia) #1');
  const hint = L.monitorHints(s).find((h) => h.id === 'throttling');
  assert.deepStrictEqual(hint.values, ['Test Card (nvidia) #1', 'thermal slowdown']);
  assert.strictEqual(hint.why, '2100 MHz');
});

test('a hint is looked up with its places open, then filled', () => {
  const s = base();
  Object.assign(s.gpus[0], { memory_used_bytes: 25000000000, throttle_reasons: ['hw_slowdown'] });
  s.engine.models[0].requests_waiting = 9;
  s.engine.placement.layers_on_cpu = 20;
  const en = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'i18n', 'en.json'), 'utf8'));
  const hints = L.monitorHints(s);
  assert.strictEqual(hints.length, 4);
  assert.deepStrictEqual(hints.filter((h) => !(h.title in en)).map((h) => h.title), []);
  lang = german;
  const words = L.monitorHints(s).map(L.monitorHintText);
  lang = null;
  assert.ok(words.includes('Grafikkarte Test Card (nvidia) drosselt: Hardware-Drosselung'), words.join(' | '));
  assert.ok(words.every((w) => !/Graphics|Requests|Part of/.test(w)), words.join(' | '));
});

console.log(`${n} tests passed`);
