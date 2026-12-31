// ==========================================================================
//    Monitor: the live numbers of GET /v1/telemetry, and nothing else.
//    - One poll of /v1/telemetry while this surface is the active one and the page is not
//      paused; the timer is cleared on a surface switch, on pause and on document hidden,
//      so a closed or hidden page polls nothing (the server sampler then stops by itself).
//    - A value the server could not read is null with a reason; the page says
//      "not available: <reason>", never a made-up 0.
//    - Curves are lines over a ring in this page (bounded by the chosen range); the newest
//      snapshot replaces the old one, so memory stays constant however long the page is open.
//    The @pure block at the top is the shared logic the tests drive (hints, grouping, the
//    ring); the page below it only draws what the pure functions return.
// ==========================================================================

    // One state for the page's whole life: a language switch rebuilds the drawing functions
    // (they close over `tr` differently) but never this state, or the bound buttons would
    // keep driving a dead copy while the timer polls a new one.
    const monitorState = {
      cardSort: 'index',
      cardDetail: null,
      hideMachineName: false,
      snap: null,
      refusal: null,
      unreachable: null,
      store: null,
      paused: false,
      intervalS: 1,
      rangeS: 300,
      timer: null,
      inFlight: false,
      seq: 0,
      hover: null,
    };
    try {
      const savedMonitor = JSON.parse(localStorage.getItem('fllm.studio.monitor.v1') || '{}');
      if (savedMonitor && typeof savedMonitor === 'object') {
        if ([1, 2, 5, 10, 30].includes(Number(savedMonitor.intervalS))) monitorState.intervalS = Number(savedMonitor.intervalS);
        if ([60, 300, 900, 3600, 86400].includes(Number(savedMonitor.rangeS))) monitorState.rangeS = Number(savedMonitor.rangeS);
        monitorState.paused = savedMonitor.paused === true;
        if (['index', 'name', 'load', 'memory'].includes(savedMonitor.cardSort)) monitorState.cardSort = savedMonitor.cardSort;
        monitorState.hideMachineName = savedMonitor.hideMachineName === true;
      }
    } catch { /* start with the defaults */ }
    function saveMonitorPrefs() {
      try { localStorage.setItem('fllm.studio.monitor.v1', JSON.stringify({ intervalS: monitorState.intervalS, rangeS: monitorState.rangeS, paused: monitorState.paused, cardSort: monitorState.cardSort, hideMachineName: monitorState.hideMachineName })); } catch { /* storage full */ }
    }

    /** The words for a slot state the server reports; an unknown state is shown as the server's own word. */
    function monitorSlotStateWord(state) {
      return state === 'running' ? tr('running') : state === 'waiting' ? tr('waiting') : state;
    }

    function build_monitorModule() {
      // @pure-begin
      const MONITOR_HINTS = [
        { id: 'card-memory', title: 'Graphics card memory nearly full: {0} is at {1}% of its memory', minPercent: 90 },
        { id: 'queue', title: 'Requests are queueing: {0} waiting', minWaiting: 4 },
        { id: 'throttling', title: 'Graphics card {0} is throttling: its clock is below three quarters of its peak', maxFraction: 0.75 },
        { id: 'cpu-part', title: 'Part of this model runs on the processor: {0} of {1} layers', minFraction: 0.25 },
      ];

      function monitorUnavailable(obj, field) {
        if (!obj || typeof obj !== 'object') return 'the server did not report it';
        const v = obj[field];
        if (v !== null && v !== undefined) return null;
        const direct = obj[`${field}_unavailable`];
        if (typeof direct === 'string' && direct.trim()) return direct;
        const list = Array.isArray(obj.unavailable) ? obj.unavailable : [];
        for (const entry of list) {
          if (typeof entry !== 'string') continue;
          const head = entry.split(':')[0].trim();
          if (head === field) return entry.trim();
        }
        return list.length && typeof list[0] === 'string' ? list[0] : 'the server did not report it';
      }

      function monitorHints(snap) {
        const out = [];
        if (!snap || typeof snap !== 'object') return out;
        const engine = snap.engine && typeof snap.engine === 'object' ? snap.engine : {};
        const cards = Array.isArray(snap.gpus) ? snap.gpus : [];
        for (const [i, card] of cards.entries()) {
          const name = monitorGpuTitleAt(cards, i);
          const used = Number(card.memory_used_bytes);
          const total = Number(card.memory_total_bytes);
          if (Number.isFinite(used) && Number.isFinite(total) && total > 0) {
            const pct = Math.round((used * 1000 / total)) / 10;
            if (pct >= MONITOR_HINTS[0].minPercent) {
              out.push({ id: 'card-memory', title: MONITOR_HINTS[0].title, values: [name, pct.toFixed(1)], why: tr('{0} of {1} bytes used', used.toLocaleString('en-US'), total.toLocaleString('en-US')) });
            }
          }
          // Throttling: the driver's own reasons first (thermal slowdown / power brake is a
          // fault at any load; a power cap at the enforced limit never fires). Without a
          // named reason, a busy card (>= 90 % load) below three quarters of its peak clock
          // is reported; an idle card clocks down on its own and says nothing.
          const reasons = Array.isArray(card.throttle_reasons) ? card.throttle_reasons.filter((r) => typeof r === 'string') : [];
          const fault = reasons.find((r) => r !== 'power_cap');
          const load = Number(card.utilisation_percent) || 0;
          const clock = card.clock_mhz == null ? NaN : Number(card.clock_mhz);
          const peak = card.clock_mhz_max == null ? NaN : Number(card.clock_mhz_max);
          const clockLow = Number.isFinite(clock) && Number.isFinite(peak) && peak > 0 && clock / peak < MONITOR_HINTS[2].maxFraction;
          // without a peak clock the second half is left out
          const whyClock = !Number.isFinite(clock) ? '' : Number.isFinite(peak) && peak > 0 ? tr('{0} MHz of {1} MHz peak', groupN(Math.round(clock)), groupN(Math.round(peak))) : `${groupN(Math.round(clock))} MHz`;
          if (fault) {
            out.push({ id: 'throttling', title: 'Graphics card {0} is throttling: {1}', values: [name, monitorThrottleWord(fault)], why: whyClock });
          } else if (reasons.includes('power_cap')) {
            // at the enforced power limit the driver holds the clock back on purpose: no fault
          } else if (load >= 90 && clockLow) {
            out.push({ id: 'throttling', title: MONITOR_HINTS[2].title, values: [name], why: whyClock });
          }
        }
        let waiting = 0;
        const models = monitorModels(engine);
        for (const m of models) waiting += Number(m.requests_waiting) || 0;
        if (!waiting) waiting = Number(engine.requests_waiting) || 0;
        if (waiting >= MONITOR_HINTS[1].minWaiting) {
          out.push({ id: 'queue', title: MONITOR_HINTS[1].title, values: [String(waiting)], why: '' });
        }
        const p = engine.placement && typeof engine.placement === 'object' ? engine.placement : null;
        if (p) {
          if (p.whole_model_on_cpu === true) {
            out.push({ id: 'cpu-part', title: 'Part of this model runs on the processor: the whole model is on the CPU', values: [], why: typeof p.summary === 'string' ? p.summary : '' });
          } else {
            const total = Number(p.layers_total);
            const onCpu = Number(p.layers_on_cpu);
            if (Number.isFinite(total) && Number.isFinite(onCpu) && total > 0 && onCpu / total >= MONITOR_HINTS[3].minFraction) {
              out.push({ id: 'cpu-part', title: MONITOR_HINTS[3].title, values: [String(onCpu), String(total)], why: typeof p.summary === 'string' ? p.summary : '' });
            }
          }
        }
        return out;
      }

      function monitorModels(engine) {
        const e = engine && typeof engine === 'object' ? engine : {};
        if (Array.isArray(e.models) && e.models.length) return e.models;
        return [{
          id: typeof e.model === 'string' ? e.model : (typeof e.loaded_model === 'string' ? e.loaded_model : ''),
          arch: e.model_arch ?? null,
          requests_running: e.requests_running ?? null,
          requests_waiting: e.requests_waiting ?? null,
        }];
      }

      function monitorMachineLabel(snap, hide) {
        const host = hide ? '' : (snap && typeof snap.hostname === 'string' ? snap.hostname.trim() : '');
        let label = host || 'this server';
        const p = snap && snap.engine && typeof snap.engine === 'object' ? snap.engine.parallel : null;
        if (p && typeof p === 'object' && Number(p.nnodes) > 1) {
          label = tr('{0} · node {1}/{2}', label, String(Number(p.node_rank) + 1), String(Number(p.nnodes)));
        }
        return label;
      }

      // The bucket store: numbers only, folded by time. One entry per series (a few hundred
      // small buckets at most), never a snapshot: memory stays constant over hours and with
      // 64 cards. A fine store at the range's width sits beside a coarse 30 s store that
      // always keeps the full day, so a larger range never starts empty (Review 2 point 12).
      function monitorBucketWidth(rangeS) {
        if (rangeS <= 300) return 1;
        if (rangeS <= 3600) return 5;
        return 30;
      }
      function monitorSeriesKeys(snap) {
        const keys = [
          ['generated', 'generated'], ['prompt', 'prompt'], ['cpu', 'cpu'], ['memory', 'memory'],
          ['disk', 'disk'], ['waiting', 'waiting'], ['kv', 'kv'],
        ];
        const cards = snap && Array.isArray(snap.gpus) ? snap.gpus : [];
        cards.forEach((c, i) => {
          keys.push([`gpu${i}.util`, 'gpu']);
          keys.push([`gpu${i}.power`, 'gpupower']);
          keys.push([`gpu${i}.temp`, 'gputemp']);
          keys.push([`gpu${i}.mem`, 'gpumem']);
        });
        return keys;
      }
      function monitorSeriesValue(snap, kind, index) {
        if (!snap || typeof snap !== 'object') return null;
        const e = snap.engine && typeof snap.engine === 'object' ? snap.engine : {};
        const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
        if (kind === 'generated') return num(e.generated_tokens_per_s);
        if (kind === 'prompt') return num(e.prompt_tokens_per_s);
        if (kind === 'gpu' || kind === 'gpupower' || kind === 'gputemp' || kind === 'gpumem') {
          const c = Array.isArray(snap.gpus) ? snap.gpus[index] : null;
          if (!c) return null;
          if (kind === 'gpu') return num(c.utilisation_percent);
          if (kind === 'gpupower') return num(c.power_w);
          if (kind === 'gputemp') return num(c.temperature_c);
          const used = Number(c.memory_used_bytes);
          const total = Number(c.memory_total_bytes);
          return Number.isFinite(used) && Number.isFinite(total) && total > 0 ? used * 100 / total : null;
        }
        if (kind === 'cpu') return num(snap.cpu ? snap.cpu.utilisation_percent : null);
        if (kind === 'memory') {
          const used = Number(snap.memory && snap.memory.used_bytes);
          const total = Number(snap.memory && snap.memory.total_bytes);
          return Number.isFinite(used) && Number.isFinite(total) && total > 0 ? used * 100 / total : null;
        }
        if (kind === 'disk') return num(snap.disk ? snap.disk.process_read_bytes_per_s : null);
        if (kind === 'waiting') return num(e.requests_waiting);
        if (kind === 'kv') {
          const pl = e.placement && typeof e.placement === 'object' ? e.placement : {};
          const used = Number(pl.kv_cache_used_blocks);
          const total = Number(pl.kv_cache_total_blocks);
          return Number.isFinite(used) && Number.isFinite(total) && total > 0 ? used * 100 / total : null;
        }
        return null;
      }
      function monitorSeriesIndex(key) {
        const m = /^gpu(\d+)\./.exec(key || '');
        return m ? Number(m[1]) : 0;
      }
      function monitorSeriesKind(key) {
        if (key.startsWith('gpu')) {
          if (key.endsWith('.power')) return 'gpupower';
          if (key.endsWith('.temp')) return 'gputemp';
          if (key.endsWith('.mem')) return 'gpumem';
          return 'gpu';
        }
        return key;
      }
      // store: { widthS, newest, byKey: Map<key, [{start,count,sum,max}]>,
      //          coarseByKey: Map<key, [{start,count,sum,max}] } (30 s, a full day)
      function monitorStoreNew() {
        return { widthS: 1, newest: 0, byKey: new Map(), coarseByKey: new Map() };
      }
      const MONITOR_COARSE_WIDTH_S = 30;
      const MONITOR_KEEP_S = 86400;
      function monitorFold(storeMap, key, when, width, v) {
        const start = Math.floor(when / width) * width;
        let entry = storeMap.get(key);
        if (!entry) { entry = []; storeMap.set(key, entry); }
        const last = entry[entry.length - 1];
        if (last && last.start === start) {
          last.count += 1; last.sum += v; last.max = Math.max(last.max, v);
        } else {
          entry.push({ start, count: 1, sum: v, max: v });
        }
      }
      function monitorStorePush(store, snap, rangeS) {
        const at = Number(snap && snap.sampled_at) || 0;
        if (at > 0 && store.newest > 0 && at <= store.newest) return store;
        if (at > 0) store.newest = at;
        const width = monitorBucketWidth(rangeS);
        if (width !== store.widthS) {
          for (const [key, entry] of store.byKey) {
            const merged = [];
            for (const b of entry) {
              const start = Math.floor(b.start / width) * width;
              const last = merged[merged.length - 1];
              if (last && last.start === start) {
                last.count += b.count; last.sum += b.sum; last.max = Math.max(last.max, b.max);
              } else {
                merged.push({ start, count: b.count, sum: b.sum, max: b.max });
              }
            }
            store.byKey.set(key, merged);
          }
          store.widthS = width;
        }
        const when = at > 0 ? at : store.newest;
        for (const [key] of monitorSeriesKeys(snap)) {
          const v = monitorSeriesValue(snap, monitorSeriesKind(key), monitorSeriesIndex(key));
          if (v === null || !Number.isFinite(v)) continue;
          monitorFold(store.byKey, key, when, width, v);
          monitorFold(store.coarseByKey, key, when, MONITOR_COARSE_WIDTH_S, v);
        }
        // Both resolutions keep the full day (a larger range never starts empty).
        const cutoff = store.newest > 0 ? store.newest - MONITOR_KEEP_S : -Infinity;
        // The fine store is capped in buckets (720 a series, as in the native app):
        // longer ranges read the coarse day copy, so memory stays bounded with 64 cards.
        for (const entry of store.byKey.values()) {
          while (entry.length > 720) entry.shift();
        }
        for (const entry of store.coarseByKey.values()) {
          while (entry.length > 1 && entry[0].start + MONITOR_COARSE_WIDTH_S <= cutoff) entry.shift();
        }
        return store;
      }
      function monitorStoreBuckets(store, key, rangeS) {
        const cutoff = store.newest > 0 && rangeS > 0 ? store.newest - rangeS : -Infinity;
        const width = monitorBucketWidth(rangeS);
        if (width !== store.widthS) {
          // Read the coarse day copy and merge it down to the requested width.
          const coarse = store.coarseByKey.get(key) || [];
          const kept = coarse.filter((b) => b.start + MONITOR_COARSE_WIDTH_S > cutoff);
          if (kept.length) {
            const out = [];
            for (const b of kept) {
              const start = Math.floor(b.start / width) * width;
              const last = out[out.length - 1];
              if (last && last.start === start) {
                last.count += b.count; last.sum += b.sum; last.max = Math.max(last.max, b.max);
              } else {
                out.push({ start, count: b.count, sum: b.sum, max: b.max });
              }
            }
            return out;
          }
        }
        const entry = store.byKey.get(key) || [];
        if (width === store.widthS || !(rangeS > 0)) {
          return entry.filter((b) => b.start + store.widthS > cutoff);
        }
        const out = [];
        for (const b of entry) {
          if (!(b.start + store.widthS > cutoff)) continue;
          const start = Math.floor(b.start / width) * width;
          const last = out[out.length - 1];
          if (last && last.start === start) {
            last.count += b.count; last.sum += b.sum; last.max = Math.max(last.max, b.max);
          } else {
            out.push({ start, count: b.count, sum: b.sum, max: b.max });
          }
        }
        return out;
      }
      function monitorBucketAvg(b) { return b.count ? b.sum / b.count : NaN; }

      function monitorFixed1(v) {
        // One number format per language (Review 2 point 10): the same locale digits
        // the integers use, here with one decimal.
        const r = Math.round(v * 10) / 10;
        try {
          return new Intl.NumberFormat(uiLocaleTag(), { minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(r);
        } catch {
          return r.toFixed(1);
        }
      }

      // The lookup fills the values in: a title with a name in it is no key any more.
      function monitorHintText(hint) { return tr(hint.title, ...hint.values); }
      function monitorGpuTitle(card, fallbackIndex) {
        const name = card && typeof card.name === 'string' ? card.name : '';
        const vendor = card && typeof card.vendor === 'string' ? card.vendor : '';
        if (!name) return `${tr('Graphics card')} #${card && card.index != null ? card.index : fallbackIndex}`;
        return vendor ? tr('{0} ({1})', name, vendor) : name;
      }
      // The same with its number when the machine has more than one card: equal cards are
      // told apart only by it.
      function monitorGpuTitleAt(cards, i) {
        const list = Array.isArray(cards) ? cards : [];
        const card = list[i];
        const title = monitorGpuTitle(card, i);
        return list.length > 1 && card && card.name ? `${title} #${i}` : title;
      }
      // The reasons every page shows before its first request; the rest name files and drivers
      // and stay as the server wrote them.
      function monitorReasonWord(reason) {
        switch (reason) {
          case 'no request has produced its first token yet': return tr('no request has produced its first token yet');
          case 'the server did not report it': return tr('the server did not report it');
          default: return reason;
        }
      }
      // The words for a throttle reason of the driver (the same as in the desktop app).
      function monitorThrottleWord(reason) {
        switch (reason) {
          case 'thermal_slowdown': return tr('thermal slowdown');
          case 'thermal_slowdown_sw': return tr('thermal slowdown (software)');
          case 'power_brake': return tr('power brake');
          case 'hw_slowdown': return tr('hardware slowdown');
          case 'power_cap': return tr('power cap');
          case 'other': return tr('throttling (driver does not name the cause)');
          default: return String(reason);
        }
      }
      function monitorGpuSortValue(card, key) {
        if (!card) return -Infinity;
        const raw = key === 'load' ? card.utilisation_percent : key === 'memory' ? card.memory_used_bytes : card.index;
        const v = typeof raw === 'number' && Number.isFinite(raw) ? raw : null;
        if (v !== null) return v;
        return key === 'index' ? 0 : -Infinity;
      }
      function monitorGpuSorted(cards, key) {
        const indexed = (Array.isArray(cards) ? cards : []).map((card, i) => ({ card, i }));
        if (key === 'name') indexed.sort((a, b) => monitorGpuTitle(a.card, a.i).toLowerCase().localeCompare(monitorGpuTitle(b.card, b.i).toLowerCase()));
        else if (key === 'load' || key === 'memory') indexed.sort((a, b) => monitorGpuSortValue(b.card, key) - monitorGpuSortValue(a.card, key));
        else indexed.sort((a, b) => a.i - b.i);
        return indexed;
      }

      function monitorFinishReasonWord(reason) {
        if (reason === 'stop') return tr('finished normally');
        if (reason === 'length') return tr('stopped at the token limit');
        if (reason === 'tool_calls') return tr('ended with tool calls');
        if (reason === 'abort') return tr('was cancelled');
        return typeof reason === 'string' && reason ? reason : '—';
      }

      function monitorSecondsText(s) {
        if (typeof s !== 'number' || !Number.isFinite(s) || s < 0) return '—';
        if (s < 1) return `${monitorFixed1(s * 1000)} ms`;
        if (s < 60) return `${monitorFixed1(s)} s`;
        const m = Math.floor(s / 60);
        const rest = Math.round(s - m * 60);
        return rest === 60 ? `${m + 1}m 00s` : `${m}m ${String(rest).padStart(2, '0')}s`;
      }
      // Space beside the plot (of 640): the curve ends where the time marks under it say.
      const MONITOR_CHART_PAD = 4;
      // One colour per card, the same as in the desktop app; refine.css holds the values for
      // the light and the dark theme.
      const monitorCardColor = (i) => i % 8 === 0 ? 'var(--primary)' : `var(--card-line-${i % 8})`;
      // The place of a mouse position in the time range, 0..1, for a chart `width` wide.
      function monitorHoverFraction(x, width) {
        const pad = MONITOR_CHART_PAD / 640 * width;
        const f = (x - pad) / (width - 2 * pad);
        return Number.isFinite(f) ? Math.max(0, Math.min(1, f)) : 0;
      }
      // The words for one place of the time range; a chart of several cards names each of them.
      function monitorHoverText(store, keys, frac, rangeS) {
        const at = store.newest - rangeS + rangeS * frac;
        const widthS = monitorBucketWidth(rangeS) || 1;
        const list = keys.split(',');
        const parts = [];
        let start = null;
        for (const key of list) {
          const b = monitorStoreBuckets(store, key, rangeS).find((x) => at >= x.start && at < x.start + widthS);
          if (!b) continue;
          start = b.start;
          const value = monitorChartValueText(key, monitorBucketAvg(b));
          parts.push(list.length > 1 ? `#${key.replace(/^gpu(\d+)\..*$/, '$1')} ${value}` : value);
        }
        if (start === null) return '';
        const ago = store.newest - start;
        return `${tr('value')}: ${parts.join(' \u00b7 ')} (${ago <= 0.5 ? tr('now') : `-${monitorSecondsText(ago)}`})`;
      }
      // What a curve shows; the English text is the key of the lookup.
      function monitorChartTitle(key) {
        switch (key.replace(/^gpu\d+\./, '')) {
          case 'generated': return 'Generation speed';
          case 'prompt': return 'Prompt speed';
          case 'waiting': return 'Waiting';
          case 'cpu': return 'Processor';
          case 'memory': case 'mem': return 'Memory';
          case 'disk': return 'Disk reads (this process)';
          case 'kv': return 'KV cache';
          case 'power': return 'Power';
          case 'temp': return 'Temperature';
          default: return 'Utilisation';
        }
      }
      function monitorChartValueText(key, v) {
        if (key === 'cpu' || key === 'memory' || key === 'kv' || /^gpu\d+\.(util|mem)$/.test(key)) return `${groupN(Math.round(v))}%`;
        if (/\.power$/.test(key)) return `${monitorFixed1(v)} W`;
        if (/\.temp$/.test(key)) return `${monitorFixed1(v)} \u00b0C`;
        if (key === 'waiting') return groupN(Math.round(Math.max(0, v)));
        if (key === 'disk') return `${bytesText(Math.round(v))}/s`;
        if (key === 'generated' || key === 'prompt') return `${monitorFixed1(v)} tok/s`;
        return monitorFixed1(v);
      }
      // @pure-end

      // ---- the surface (state and prefs live OUTSIDE the build function, see above) ----
      const state2 = monitorState;

      const esc = (s) => escapeHtml(String(s ?? ''));
      const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
      const int = (v) => (typeof v === 'number' && Number.isFinite(v) ? Math.trunc(v) : null);
      function groupN(n) {
        try { return new Intl.NumberFormat(uiLocaleTag()).format(Number(n) || 0); }
        catch { return String(Math.trunc(Number(n) || 0)); }
      }
      function bytesText(b) { return formatBytes(Number(b) || 0); }
      function naText(obj, field) { return `${tr('not available')}: ${monitorReasonWord(monitorUnavailable(obj, field) || '')}`; }
      function naHtml(obj, field) { return `<span class="monitor-na">${esc(naText(obj, field))}</span>`; }
      function pctHtml(obj, field) {
        const v = num(obj && obj[field]);
        return v === null ? naHtml(obj, field) : `${groupN(Math.round(v))}%`;
      }
      function rateHtml(obj, field, unit) {
        const v = num(obj && obj[field]);
        return v === null ? naHtml(obj, field) : `${monitorFixed1(v)} ${unit}`;
      }
      function countHtml(obj, field) {
        const v = int(obj && obj[field]);
        return v === null ? naHtml(obj, field) : groupN(v);
      }
      function bytesHtml(obj, field) {
        const v = int(obj && obj[field]);
        return v === null ? naHtml(obj, field) : esc(bytesText(v));
      }

      function rowHtml(label, valueHtml) {
        return `<div class="monitor-row"><span class="monitor-label">${esc(tr(label))}</span><span class="monitor-value">${valueHtml}</span></div>`;
      }
      function cardHtml(title, inner) {
        return `<div class="app-card monitor-card"><div class="app-card-title">${esc(tr(title))}</div>${inner}</div>`;
      }
      // One chart with several lines: one curve per card (up to eight), each in its own
      // colour, over the same [now - range, now] axis as chartHtml. Returns the heading
      // (metric + card names) and the SVG; empty when no card has data yet.
      function chartHtmlMulti(indices, kind, fixedPercent, unit) {
        if (!state2.store) state2.store = monitorStoreNew();
        const series = indices.map((i) => ({ i, key: `gpu${i}.${kind}`, buckets: monitorStoreBuckets(state2.store, `gpu${i}.${kind}`, state2.rangeS) }));
        const withData = series.filter((s) => s.buckets.length);
        if (!withData.length) return `<div class="monitor-chart-head">${esc(tr('not available'))}</div>`;
        const W = 640, H = 90, padL = MONITOR_CHART_PAD, padR = MONITOR_CHART_PAD, padT = 8, padB = 8;
        const plotW = W - padL - padR, plotH = H - padT - padB;
        const widthS = monitorBucketWidth(state2.rangeS) || 1;
        const t1 = state2.store.newest || 0;
        const t0 = t1 - Math.max(state2.rangeS, widthS);
        let lo = 0, hi = 100;
        if (!fixedPercent) {
          lo = Infinity; hi = -Infinity;
          for (const s of withData) for (const b of s.buckets) { lo = Math.min(lo, Math.min(b.max, monitorBucketAvg(b))); hi = Math.max(hi, b.max); }
          if (!Number.isFinite(lo)) { lo = 0; hi = 1; } else if (!(hi > lo)) hi = lo + 1;
        }
        const X = (time) => padL + (time - t0) / (t1 - t0) * plotW;
        const Y = (v) => padT + (1 - (v - lo) / (hi - lo)) * plotH;
        const f1 = (v) => v.toFixed(1);
        let body = `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="var(--border)" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
        body += `<line x1="${padL}" y1="${padT}" x2="${padL + plotW}" y2="${padT}" stroke="var(--border)" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
        withData.forEach((s) => {
          const color = monitorCardColor(s.i);
          let runs = [[]];
          let prevT = -Infinity;
          for (const b of s.buckets) {
            if (b.start - prevT > widthS * 2.5 && runs[runs.length - 1].length) runs.push([]);
            runs[runs.length - 1].push(`${f1(X(b.start))},${f1(Y(monitorBucketAvg(b)))}`);
            prevT = b.start;
          }
          for (const run of runs) {
            if (!run.length) continue;
            body += `<polyline points="${run.join(' ')}" fill="none" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>`;
          }
        });
        const scaleHi = fixedPercent ? `${groupN(Math.round(hi))}%` : (unit ? `${monitorFixed1(hi)} ${unit}` : monitorFixed1(hi));
        const scaleLo = fixedPercent ? `${groupN(Math.round(lo))}%` : (unit ? `${monitorFixed1(lo)} ${unit}` : monitorFixed1(lo));
        const span = state2.rangeS;
        const mark = (ago) => ago <= 0 ? tr('now') : `-${monitorSecondsText(ago)}`;
        const label = kind === 'mem' ? tr('Memory') : tr('Utilisation');
        const svg = `<svg class="monitor-chart" data-monitor-key="${esc(withData.map((s) => s.key).join(','))}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${esc(label)}">${body}</svg>`;
        const legend = withData.map((s) => `<span style="color:${monitorCardColor(s.i)}">${esc(monitorGpuTitleAt(state2.snap.gpus, s.i))}</span>`).join(' \u00b7 ');
        return `<div class="monitor-chart-head">${esc(label)}: ${legend}</div><div class="monitor-chart-scale">${esc(scaleHi)}</div>${svg}<div class="monitor-chart-scale">${esc(scaleLo)}</div><div class="monitor-chart-hover" role="status"></div><div class="monitor-chart-times"><span>${esc(mark(span))}</span><span>${esc(mark(span / 2))}</span><span>${esc(mark(0))}</span></div>`;
      }

      function chartHtml(key, fixedPercent) {
        if (!state2.store) state2.store = monitorStoreNew();
        const buckets = monitorStoreBuckets(state2.store, key, state2.rangeS);
        const fmt = (v) => monitorChartValueText(key, v);
        const lastB = buckets[buckets.length - 1] || null;
        let sum = 0, n = 0;
        for (const b of buckets) { sum += b.sum; n += b.count; }
        const headLabel = monitorChartTitle(key);
        const head = lastB
          ? `${esc(tr(headLabel))}: ${esc(fmt(monitorBucketAvg(lastB)))} (${esc(tr('average'))} ${esc(n ? fmt(sum / n) : '')})`
          : '';
        if (!buckets.length) return `<div class="monitor-chart-head">${esc(tr('not available'))}</div>`;
        const W = 640, H = 90, padL = MONITOR_CHART_PAD, padR = MONITOR_CHART_PAD, padT = 8, padB = 8;
        const plotW = W - padL - padR, plotH = H - padT - padB;
        const widthS = monitorBucketWidth(state2.rangeS) || 1;
        // The x axis is [now - range, now] (Review 2 point 7): twenty seconds of data in
        // a five-minute range hug the right edge, they do not stretch across the plot.
        const t1 = state2.store.newest || (buckets[buckets.length - 1].start + widthS);
        const t0 = t1 - Math.max(state2.rangeS, widthS);
        let lo = 0, hi = 100;
        if (!fixedPercent) {
          lo = Infinity; hi = -Infinity;
          for (const b of buckets) { lo = Math.min(lo, Math.min(b.max, monitorBucketAvg(b))); hi = Math.max(hi, b.max); }
          if (!Number.isFinite(lo)) { lo = 0; hi = 1; } else if (!(hi > lo)) hi = lo + 1;
        }
        const X = (time) => padL + (time - t0) / (t1 - t0) * plotW;
        const Y = (v) => padT + (1 - (v - lo) / (hi - lo)) * plotH;
        const f1 = (v) => v.toFixed(1);
        let body = `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="var(--border)" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
        body += `<line x1="${padL}" y1="${padT}" x2="${padL + plotW}" y2="${padT}" stroke="var(--border)" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
        let band = '';
        for (const b of buckets) band += `${f1(X(b.start))},${f1(Y(b.max))} `;
        for (let i = buckets.length - 1; i >= 0; i--) band += `${f1(X(buckets[i].start))},${f1(Y(monitorBucketAvg(buckets[i])))} `;
        body += `<polygon points="${band.trim()}" fill="var(--primary)" fill-opacity="0.13" stroke="none"/>`;
        let runs = [[]];
        let prevT = -Infinity;
        for (const b of buckets) {
          if (b.start - prevT > widthS * 2.5 && runs[runs.length - 1].length) runs.push([]);
          runs[runs.length - 1].push(`${f1(X(b.start))},${f1(Y(monitorBucketAvg(b)))}`);
          prevT = b.start;
        }
        for (const run of runs) {
          if (!run.length) continue;
          body += `<polyline points="${run.join(' ')}" fill="none" stroke="var(--primary)" stroke-width="1.6" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>`;
        }
        const last = buckets[buckets.length - 1];
        // A round line end instead of a circle: a stretched circle would be an ellipse.
        body += `<line x1="${f1(X(last.start))}" y1="${f1(Y(monitorBucketAvg(last)))}" x2="${f1(X(last.start))}" y2="${f1(Y(monitorBucketAvg(last)))}" stroke="var(--primary)" stroke-width="5" stroke-linecap="round" vector-effect="non-scaling-stroke"/>`;
        // The scale numbers at the plot edges (Review 2 point 8): upper and lower value
        // with unit, so a curve is readable without guessing.
        const scaleHi = fmt(hi);
        const scaleLo = fmt(lo);
        const span = state2.rangeS;
        const mark = (ago) => ago <= 0 ? tr('now') : `-${monitorSecondsText(ago)}`;
        const svg = `<svg class="monitor-chart" data-monitor-key="${esc(key)}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${head}">${body}</svg>`;
        return `<div class="monitor-chart-head">${head}</div><div class="monitor-chart-scale">${esc(scaleHi)}</div>${svg}<div class="monitor-chart-scale">${esc(scaleLo)}</div><div class="monitor-chart-hover" role="status"></div><div class="monitor-chart-times"><span>${esc(mark(span))}</span><span>${esc(mark(span / 2))}</span><span>${esc(mark(0))}</span></div>`;
      }

      function renderMonitor() {
        const pane = $('surface-monitor');
        if (!pane) return;
        const body = pane.querySelector('#monitorBody');
        if (!body) return;
        const snap = state2.snap;
        const engine = snap && snap.engine && typeof snap.engine === 'object' ? snap.engine : {};
        let html = '';
        if (state2.refusal) {
          html += `<div class="app-card monitor-card" role="alert"><div class="app-card-title">${esc(tr('The server refused this key'))}</div><p class="app-item-desc">${esc(state2.refusal)}</p><p class="app-item-desc">${esc(tr('Use a full API key (any key that may chat) or a telemetry-only key. On an open server no key is needed.'))}</p></div>`;
        }
        if (state2.unreachable) {
          html += `<p class="app-item-desc" role="status">${esc(tr('The server does not answer: {0}. The monitor tries again with the next refresh.', state2.unreachable))}</p>`;
        }
        if (!snap) {
          html += `<p class="app-item-desc">${esc(tr('Nothing to show yet: no numbers have come back from the server.'))}</p>`;
          body.innerHTML = html;
          return;
        }
        // Hints.
        const hs = monitorHints(snap);
        if (hs.length) {
          html += cardHtml('Please note', hs.map((h) => {
            const title = monitorHintText(h);
            return `<div class="monitor-hint"><div>${esc(title)}</div>${h.why ? `<div class="app-item-desc">${esc(h.why)}</div>` : ''}</div>`;
          }).join(''));
        }
        // Speed.
        {
          let inner = chartHtml('generated', false);
          inner += chartHtml('prompt', false);
          const mean = num(engine.ttft_mean_s);
          if (mean === null) {
            inner += rowHtml('Time to first token', naHtml(engine, 'ttft_mean_s'));
          } else {
            const detail = `${tr('mean')} ${monitorSecondsText(mean)} · ${tr('median (p50)')} ${monitorSecondsText(num(engine.ttft_p50_s))} · ${tr('p95')} ${monitorSecondsText(num(engine.ttft_p95_s))}`;
            inner += rowHtml('Time to first token', esc(detail));
            const n = int(engine.ttft_requests);
            if (n !== null) inner += `<div class="app-item-desc">${esc(tr('Based on {0} requests', groupN(n)))}</div>`;
          }
          html += cardHtml('Speed', inner);
        }
        // Models (and the parallel group).
        {
          const models = monitorModels(engine);
          let inner = '';
          if (models.length > 1) inner += `<div class="app-item-desc">${esc(tr('{0} models are loaded', groupN(models.length)))}</div>`;
          for (const m of models) {
            inner += `<div class="monitor-model"><div class="monitor-model-name">${esc(m.id || tr('no model is loaded'))}</div>`;
            if (typeof m.arch === 'string' && m.arch) inner += `<div class="app-item-desc">${esc(m.arch)}</div>`;
            inner += rowHtml('Running', countHtml(m, 'requests_running'));
            inner += rowHtml('Waiting', countHtml(m, 'requests_waiting'));
            inner += rowHtml('Size', int(m.size_bytes) === null ? naHtml(m, 'size_bytes') : esc(bytesText(int(m.size_bytes))));
            if (int(m.context) !== null) inner += rowHtml('Context', groupN(int(m.context)));
            inner += '</div>';
          }
          const p = engine.parallel;
          if (p && typeof p === 'object') {
            inner += `<div class="monitor-model"><div class="monitor-model-name">${esc(tr('Parallel group'))}: ${esc(String(p.tensor_parallel ?? 1))} × ${esc(String(p.pipeline_parallel ?? 1))} · ${esc(tr('ranks on this machine'))} ${groupN(Number(p.world_size) || 0)} · ${esc(tr('node'))} ${groupN((Number(p.node_rank) || 0) + 1)}/${groupN(Number(p.nnodes) || 1)}</div>`;
            const ranks = Array.isArray(p.local_ranks) ? p.local_ranks : [];
            for (const r of ranks) {
              const layers = Array.isArray(r.layers) && r.layers.length === 2 ? `${groupN(Number(r.layers[0]) || 0)}–${groupN(Number(r.layers[1]) || 0)}` : '—';
              inner += `<div class="app-item-desc">${esc(tr('Rank'))} ${groupN(Number(r.rank) || 0)} (${groupN(Number(r.world_rank) || 0)}): ${esc(String(r.device ?? ''))} · ${esc(tr('stage'))} ${groupN(Number(r.stage) || 0)} · ${esc(layers)}</div>`;
            }
            inner += '</div>';
          }
          html += cardHtml('Models', inner);
        }
        // Requests.
        {
          let inner = rowHtml('Running now', countHtml(engine, 'requests_running'));
          // Waiting stands once: the chart heading carries the number (Review 2 point 10).
          inner += chartHtml('waiting', false);
          inner += rowHtml('Slots in all', countHtml(engine, 'max_sequences'));
          const slots = Array.isArray(engine.running_slots) ? engine.running_slots : [];
          inner += `<div class="monitor-sub">${esc(tr('Running and waiting requests'))}</div>`;
          if (slots.length) {
            for (const s of slots.slice(0, 64)) {
              const slot = typeof s.slot === 'number' ? s.slot : null;
              const slotPrefix = slot === null ? '' : `#${esc(String(slot))} · `;
              inner += `<div class="monitor-line">${slotPrefix}${esc(monitorSlotStateWord(String(s.state ?? '')))} · ${groupN(Number(s.prompt_tokens) || 0)} ${esc(tr('prompt tokens'))} · ${groupN(Number(s.generated_tokens) || 0)} ${esc(tr('generated'))} · ${esc(monitorSecondsText(num(s.age_s)))} · ${esc(monitorFixed1(Number(s.tokens_per_s) || 0))} tok/s</div>`;
            }
            if (slots.length > 64) inner += `<div class="app-item-desc">${esc(tr('and {0} more', groupN(slots.length - 64)))}</div>`;
          } else {
            inner += `<div class="app-item-desc">${esc(tr('No requests are running right now.'))}</div>`;
          }
          inner += `<div class="monitor-sub">${esc(tr('Recently finished'))}</div>`;
          const recent = Array.isArray(engine.recent_requests) ? engine.recent_requests : [];
          if (recent.length) {
            for (const r of [...recent].reverse().slice(0, 12)) {
              const ttft = num(r.ttft_s) === null ? tr('no token came') : `${tr('first token after')} ${monitorSecondsText(num(r.ttft_s))}`;
              inner += `<div class="monitor-line">${groupN(Number(r.prompt_tokens) || 0)} ${esc(tr('prompt'))} · ${groupN(Number(r.generated_tokens) || 0)} ${esc(tr('generated'))} · ${esc(ttft)} · ${esc(monitorFinishReasonWord(r.finish_reason))}${r.from_cache === true ? ` · ${esc(tr('answered from the cache'))}` : ''}</div>`;
            }
          } else {
            inner += `<div class="app-item-desc">${esc(tr('No finished request yet this run.'))}</div>`;
          }
          html += cardHtml('Requests', inner);
        }
        // Graphics cards, grouped by the machine that holds them: a compact table
        // (sort + bar per card) that stays usable with 64 cards; Details opens one card.
        {
          let inner = `<div class="app-item-desc">${esc(tr('Graphics cards of'))}: ${esc(monitorMachineLabel(snap, state2.hideMachineName))}</div>`;
          const cards = Array.isArray(snap.gpus) ? snap.gpus : [];
          const gpuDetail = (card, i) => {
            let b = `<div class="monitor-card-block"><div class="monitor-model-name">${esc(monitorGpuTitleAt(cards, i))}</div>`;
            b += chartHtml(`gpu${i}.util`, true);
            b += chartHtml(`gpu${i}.power`, false);
            b += chartHtml(`gpu${i}.temp`, false);
            b += chartHtml(`gpu${i}.mem`, true);
            b += rowHtml('Utilisation', pctHtml(card, 'utilisation_percent'));
            const used = int(card.memory_used_bytes);
            const total = int(card.memory_total_bytes);
            b += rowHtml('Memory', (used !== null && total !== null)
              ? `${esc(bytesText(used))} / ${esc(bytesText(total))} (${groupN(Math.round(used * 100 / Math.max(1, total)))}%)`
              : naHtml(card, 'memory_used_bytes'));
            const temp = num(card.temperature_c);
            b += rowHtml('Temperature', temp === null ? naHtml(card, 'temperature_c') : `${esc(monitorFixed1(temp))} °C`);
            const power = num(card.power_w);
            const limit = num(card.power_limit_w);
            b += rowHtml('Power', power === null ? naHtml(card, 'power_w')
              : (limit === null ? `${esc(monitorFixed1(power))} W` : `${esc(monitorFixed1(power))} W / ${esc(monitorFixed1(limit))} W`));
            const clock = int(card.clock_mhz);
            const peak = int(card.clock_mhz_max);
            b += rowHtml('Clock', clock === null ? naHtml(card, 'clock_mhz')
              : (peak === null ? `${groupN(clock)} MHz` : `${groupN(clock)} ${esc(tr('of'))} ${groupN(peak)} MHz`));
            const w = int(card.pcie_width);
            const g = int(card.pcie_generation);
            b += rowHtml('PCIe', (w !== null && g !== null) ? `x${w} · Gen ${g}` : naHtml(card, 'pcie_width'));
            const rx = num(card.pcie_rx_mb_s);
            const tx = num(card.pcie_tx_mb_s);
            b += rowHtml('PCIe rate', (rx !== null && tx !== null)
              ? `${esc(bytesText(Math.round(rx * 1e6)))}/s · ${esc(bytesText(Math.round(tx * 1e6)))}/s`
              : naHtml(card, 'pcie_rx_mb_s'));
            if (typeof card.driver_version === 'string' && card.driver_version) b += rowHtml('Driver', esc(card.driver_version));
            if (Array.isArray(card.unavailable)) {
              for (const entry of card.unavailable) {
                if (typeof entry === 'string') b += `<div class="app-item-desc">${esc(tr('not available'))}: ${esc(entry)}</div>`;
              }
            }
            b += `<button type="button" class="monitor-btn" data-monitor-card-back>${esc(tr('Back to the table'))}</button></div>`;
            return b;
          };
          if (cards.length) {
            const detailIdx = cards.findIndex((c) => (int(c.index) ?? 0) === state2.cardDetail);
            if (state2.cardDetail !== null && detailIdx >= 0) {
              inner += gpuDetail(cards[detailIdx], detailIdx);
            } else {
              const bar = (v, color) => {
                const pct = v === null ? 0 : Math.max(0, Math.min(100, v));
                return `<span class="monitor-bar" role="img" aria-label="${v === null ? esc(tr('not available')) : `${groupN(Math.round(v))}%`}"><i style="width:${pct}%;background:${color}"></i></span>`;
              };
              const cell = (v) => (v === null ? '—' : v);
              inner += `<div class="monitor-table" role="table"><div class="monitor-thead" role="row">`
                + `<span role="columnheader">${esc(tr('Name'))}</span><span role="columnheader">${esc(tr('Utilisation'))}</span>`
                + `<span role="columnheader">${esc(tr('Memory'))}</span><span role="columnheader">${esc(tr('Temperature'))}</span>`
                + `<span role="columnheader">${esc(tr('Power'))}</span><span role="columnheader">${esc(tr('Details'))}</span></div>`;
              for (const { card, i } of monitorGpuSorted(cards, state2.cardSort)) {
                const load = num(card.utilisation_percent);
                const used = int(card.memory_used_bytes);
                const total = int(card.memory_total_bytes);
                const memPct = (used !== null && total !== null && total > 0) ? Math.round(used * 100 / total) : null;
                const temp = num(card.temperature_c);
                const power = num(card.power_w);
                const idx = int(card.index) ?? i;
                inner += `<div class="monitor-trow" role="row"><span class="monitor-tname" style="color:${monitorCardColor(i)}">${esc(monitorGpuTitleAt(cards, i))}</span>`
                  + `<span>${bar(load, monitorCardColor(i))} ${esc(cell(load === null ? null : `${groupN(Math.round(load))}%`))}</span>`
                  + `<span>${esc(cell(memPct === null ? null : `${groupN(memPct)}%`))}</span>`
                  + `<span>${esc(cell(temp === null ? null : `${monitorFixed1(temp)} °C`))}</span>`
                  + `<span>${esc(cell(power === null ? null : `${monitorFixed1(power)} W`))}</span>`
                  + `<span><button type="button" class="monitor-btn" data-monitor-card-detail="${idx}">${esc(tr('Details'))}</button></span></div>`;
              }
              inner += '</div>';
              if (cards.length <= 8) {
                // Several cards as several lines in one picture (Review 2 point 11).
                inner += chartHtmlMulti(cards.map((c, i) => i), 'util', true, '');
                inner += chartHtmlMulti(cards.map((c, i) => i), 'mem', true, '');
              }
            }
          } else {
            inner += `<p class="app-item-desc">${esc(tr('No graphics card sensors reported (CPU only, or the card library is unavailable).'))}</p>`;
          }
          html += cardHtml('Graphics cards', inner);
        }
        // The machine of the server: processor, memory, disk, network.
        {
          const cpu = snap.cpu && typeof snap.cpu === 'object' ? snap.cpu : {};
          const mem = snap.memory && typeof snap.memory === 'object' ? snap.memory : {};
          const disk = snap.disk && typeof snap.disk === 'object' ? snap.disk : {};
          const net = snap.network && typeof snap.network === 'object' ? snap.network : {};
          let inner = `<div class="app-item-desc">${esc(tr('Machine of the server'))}: ${esc(monitorMachineLabel(snap, state2.hideMachineName))}</div>`;
          inner += chartHtml('cpu', true);
          const classes = Array.isArray(cpu.classes) ? cpu.classes : [];
          for (const c of classes) {
            const v = num(c.utilisation_percent);
            inner += rowHtml(`Class ${groupN(Number(c.rank) || 0)}`, v === null
              ? naHtml(c, 'utilisation_percent')
              : `${groupN(Math.round(v))}% · ${groupN(Number(c.cores) || 0)} ${esc(tr('cores'))} · ${groupN(Number(c.threads) || 0)} ${esc(tr('threads'))}`);
          }
          const proc = num(cpu.process_percent);
          inner += rowHtml('This process', proc === null ? naHtml(cpu, 'process_percent') : `${esc(monitorFixed1(proc))}% (${esc(tr('100% is one core'))})`);
          inner += chartHtml('memory', true);
          const used = int(mem.used_bytes);
          const total = int(mem.total_bytes);
          const avail = int(mem.available_bytes);
          inner += rowHtml('Memory', (used !== null && total !== null && avail !== null)
            ? `${esc(bytesText(used))} / ${esc(bytesText(total))} (${esc(tr('available'))} ${esc(bytesText(avail))})${mem.container_limited === true ? ` · ${esc(tr('container limit'))}` : ''}`
            : naHtml(mem, 'used_bytes'));
          inner += rowHtml('Resident', bytesHtml(mem, 'process_rss_bytes'));
          const readTotal = int(disk.process_read_bytes_total);
          const readRate = num(disk.process_read_bytes_per_s);
          inner += chartHtml('disk', false);
          inner += rowHtml('Disk reads, total', readTotal !== null ? esc(bytesText(readTotal)) : naHtml(disk, 'process_read_bytes_total'));
          const rx = num(net.received_bytes_per_s);
          const tx = num(net.sent_bytes_per_s);
          inner += rowHtml('Network', (rx !== null && tx !== null)
            ? `${esc(tr('in'))} ${esc(bytesText(Math.round(rx)))}/s · ${esc(tr('out'))} ${esc(bytesText(Math.round(tx)))}/s`
            : naHtml(net, 'received_bytes_per_s'));
          const probe = num(snap.probe_ms);
          inner += rowHtml('Sample', probe === null ? naHtml(snap, 'probe_ms') : `${esc(monitorFixed1(probe))} ms`);
          if (snap.stale === true) inner += `<div class="app-item-desc">${esc(tr('The sample is old'))}</div>`;
          html += cardHtml("This machine (the server's)", inner);
        }
        // Caches and speculation.
        {
          let inner = rowHtml('Output cache hits', countHtml(engine, 'cache_hits'));
          inner += rowHtml('Output cache misses', countHtml(engine, 'cache_misses'));
          inner += rowHtml('Prefix cache hits', countHtml(engine, 'prefix_cache_hits'));
          const spec = engine.speculation && typeof engine.speculation === 'object' ? engine.speculation : {};
          inner += rowHtml('Speculation steps', countHtml(spec, 'steps'));
          const acc = num(spec.acceptance_rate);
          inner += rowHtml('Speculation acceptance', acc === null ? naHtml(spec, 'acceptance_rate') : `${groupN(Math.round(acc * 100))}%`);
          const mt = num(spec.mean_tokens_per_step);
          inner += rowHtml('Mean tokens per step', mt === null ? naHtml(spec, 'mean_tokens_per_step') : esc(monitorFixed1(mt)));
          const ec = engine.expert_cache;
          if (ec && typeof ec === 'object') {
            inner += `<div class="monitor-sub">${esc(tr('Expert cache: on'))}</div>`;
            inner += rowHtml('Resident', bytesHtml(ec, 'resident_bytes'));
            inner += rowHtml('Budget', bytesHtml(ec, 'budget_bytes'));
            const ratio = num(ec.hit_ratio);
            if (ratio !== null) inner += rowHtml('Hit ratio', `${groupN(Math.round(ratio * 100))}%`);
          } else {
            inner += `<div class="app-item-desc">${esc(tr('Expert cache: not in use here (no expert layer streams from host memory).'))}</div>`;
          }
          const p = engine.placement;
          if (p && typeof p === 'object') {
            inner += `<div class="monitor-sub">${esc(tr('Where the model runs'))}</div>`;
            const onCard = int(p.layers_on_card);
            const onCpu = int(p.layers_on_cpu);
            const layersTotal = int(p.layers_total);
            if (onCard !== null && onCpu !== null && layersTotal !== null && layersTotal > 0) {
              inner += `<div class="monitor-line">${esc(tr('{0} layers on the card, {1} layers on the processor, {2} in all', groupN(onCard), groupN(onCpu), groupN(layersTotal)))}</div>`;
            } else if (p.whole_model_on_cpu === true) {
              inner += `<div class="monitor-line">${esc(tr('Every layer runs on the processor.'))}</div>`;
            } else {
              inner += rowHtml('Layers', naHtml(p, 'layers_total'));
            }
            const kvUsed = int(p.kv_cache_used_blocks);
            const kvTotal = int(p.kv_cache_total_blocks);
            inner += chartHtml('kv', true);
            if (kvUsed !== null && kvTotal !== null && kvTotal > 0) {
              inner += rowHtml('KV blocks', `${groupN(kvUsed)} / ${groupN(kvTotal)}`);
            }
            if (typeof p.summary === 'string' && p.summary) inner += `<div class="app-item-desc">${esc(p.summary)}</div>`;
          }
          html += cardHtml('Caches and speculation', inner);
        }
        // Session totals.
        {
          let inner = rowHtml('Requests since the start', countHtml(engine, 'requests_total'));
          inner += rowHtml('Prompt tokens in all', countHtml(engine, 'prompt_tokens_total'));
          inner += rowHtml('Generated tokens in all', countHtml(engine, 'generated_tokens_total'));
          const up = num(engine.uptime_s);
          inner += rowHtml('Server up for', up === null ? naHtml(engine, 'uptime_s') : esc(monitorSecondsText(up)));
          const estate = engine.draining === true ? tr('draining (finishing running requests, taking no new ones)')
            : (engine.ready === true ? tr('ready') : (engine.ready === false ? tr('not ready yet') : '—'));
          inner += rowHtml('Server state', esc(estate));
          html += cardHtml('Since the server started', inner);
        }
        body.innerHTML = html;
        syncMonitorControls();
        monitorHoverBind();
        monitorHoverWrite();
      }

      // The value under the mouse (Review 3 point 7): one handler on the pane reads the
      // chart under the pointer back to its bucket and writes the readout line under it.
      function monitorHoverBind() {
        const pane = $('surface-monitor');
        if (!pane || pane.dataset.monitorHover) return;
        pane.dataset.monitorHover = '1';
        pane.addEventListener('mousemove', (ev) => {
          const svg = ev.target && typeof ev.target.closest === 'function' ? ev.target.closest('svg.monitor-chart') : null;
          const rect = svg ? svg.getBoundingClientRect() : null;
          state2.hover = rect && rect.width > 0 ? { key: svg.dataset.monitorKey, frac: monitorHoverFraction(ev.clientX - rect.left, rect.width) } : null;
          monitorHoverWrite();
        });
        pane.addEventListener('mouseleave', () => { state2.hover = null; monitorHoverWrite(); });
      }
      // Writes the readout of the chart under the mouse. Every redraw replaces the charts, so
      // it runs after each of them too: the value stays while the mouse rests.
      function monitorHoverWrite() {
        const pane = $('surface-monitor');
        if (!pane) return;
        const hover = state2.hover;
        pane.querySelectorAll('svg.monitor-chart').forEach((svg) => {
          let out = svg.nextElementSibling;
          while (out && !out.classList.contains('monitor-chart-hover')) out = out.nextElementSibling;
          if (out) out.textContent = hover && state2.store && svg.dataset.monitorKey === hover.key ? monitorHoverText(state2.store, hover.key, hover.frac, state2.rangeS) : '';
        });
      }
      function syncMonitorControls() {
        const pane = $('surface-monitor');
        if (!pane) return;
        const pause = pane.querySelector('#monitorPause');
        if (pause) {
          pause.textContent = tr(state2.paused ? 'Resume' : 'Pause');
          pause.setAttribute('aria-pressed', String(state2.paused));
        }
        const stateLine = pane.querySelector('#monitorStateLine');
        if (stateLine) {
          stateLine.textContent = state2.paused ? tr('Paused: polling is stopped.')
            : (state2.snap ? tr('Live: the numbers of the server this window is connected to.') : tr('Waiting for the first numbers of the server…'));
        }
        const intervalText = pane.querySelector('#monitorIntervalText');
        if (intervalText) intervalText.textContent = `${tr('Refresh every')}: ${state2.intervalS} s`;
        pane.querySelectorAll('[data-monitor-range]').forEach((b) => {
          const on = Number(b.dataset.monitorRange) === state2.rangeS;
          b.classList.toggle('active', on);
          b.setAttribute('aria-pressed', String(on));
        });
        pane.querySelectorAll('[data-monitor-cardsort]').forEach((b) => {
          const on = b.dataset.monitorCardsort === state2.cardSort;
          b.classList.toggle('active', on);
          b.setAttribute('aria-pressed', String(on));
        });
        const hideBtn = pane.querySelector('#monitorHideMachine');
        if (hideBtn) {
          hideBtn.textContent = tr('Hide machine name');
          hideBtn.setAttribute('aria-pressed', String(state2.hideMachineName));
        }
        pane.querySelectorAll('[data-monitor-interval]').forEach((b) => {
          const on = Number(b.dataset.monitorInterval) === state2.intervalS;
          b.classList.toggle('active', on);
          b.setAttribute('aria-pressed', String(on));
        });
      }

      function stopMonitorTimer() {
        if (state2.timer !== null) { clearInterval(state2.timer); state2.timer = null; }
      }

      function monitorVisible() {
        const pane = $('surface-monitor');
        return Boolean(pane && pane.classList.contains('active')) && !document.hidden;
      }

      async function pollMonitor() {
        if (state2.paused || state2.inFlight || !monitorVisible()) return;
        const seq = ++state2.seq;
        state2.inFlight = true;
        try {
          const res = await apiFetch('/v1/telemetry');
          const text = await res.text();
          if (seq !== state2.seq || !monitorVisible()) return;
          if (res.ok) {
            let data = null;
            try { data = JSON.parse(text); } catch { data = null; }
            if (data && typeof data === 'object' && 'telemetry_version' in data) {
              state2.snap = data;
              state2.refusal = null;
              state2.unreachable = null;
              if (!state2.store) state2.store = monitorStoreNew();
              monitorStorePush(state2.store, data, state2.rangeS);
            } else {
              state2.refusal = tr('the answer is not telemetry (no telemetry_version); is this an fLLM server?');
            }
          } else if (res.status === 401 || res.status === 403) {
            let code = '';
            let message = '';
            try { const d = JSON.parse(text); code = (d && d.error && d.error.code) || ''; message = (d && d.error && d.error.message) || ''; } catch { /* the status alone speaks */ }
            state2.refusal = `${tr('The server refused this key')} (${res.status}${code ? `, ${code}` : ''}). ${message ? `${message} ` : ''}${tr('Use a full API key (any key that may chat) or a telemetry-only key.')}`;
            state2.unreachable = null;
          } else {
            state2.refusal = tr('the server answered {0}: {1}', String(res.status), text.trim().slice(0, 300));
          }
        } catch (e) {
          if (seq === state2.seq) state2.unreachable = String((e && e.message) || e);
        } finally {
          if (seq === state2.seq) state2.inFlight = false;
          renderMonitor();
        }
      }

      function startMonitorTimer() {
        stopMonitorTimer();
        if (state2.paused || !monitorVisible()) return;
        state2.timer = setInterval(() => { pollMonitor(); }, Math.max(1, state2.intervalS) * 1000);
      }

      function onMonitorShown() {
        renderMonitor();
        pollMonitor();
        startMonitorTimer();
      }
      function onMonitorHidden() {
        stopMonitorTimer();
        state2.seq += 1;
        state2.inFlight = false;
      }

      // The controls live in shell.html and are bound once; a rebuild (a language switch)
      // redraws with the new words and rebinds nothing.
      {
        const pane = $('surface-monitor');
        if (pane && !pane.dataset.monitorBound) {
          pane.dataset.monitorBound = '1';
          const head = pane.querySelector('#monitorControls');
          if (head) {
            head.addEventListener('click', (e) => {
              const rangeBtn = e.target.closest('[data-monitor-range]');
              if (rangeBtn) {
                state2.rangeS = Number(rangeBtn.dataset.monitorRange);
                saveMonitorPrefs();
                if (state2.store) {
                  // re-fold into the new width and prune to the new range in one pass
                  monitorStorePush(state2.store, { sampled_at: state2.store.newest }, state2.rangeS);
                }
                renderMonitor();
                return;
              }
              const sortBtn = e.target.closest('[data-monitor-cardsort]');
              if (sortBtn) {
                state2.cardSort = sortBtn.dataset.monitorCardsort;
                saveMonitorPrefs();
                syncMonitorControls();
                renderMonitor();
                return;
              }
              if (e.target.closest('#monitorHideMachine')) {
                state2.hideMachineName = !state2.hideMachineName;
                saveMonitorPrefs();
                syncMonitorControls();
                renderMonitor();
                return;
              }
              const intBtn = e.target.closest('[data-monitor-interval]');
              if (intBtn) {
                state2.intervalS = Number(intBtn.dataset.monitorInterval);
                saveMonitorPrefs();
                startMonitorTimer();
                syncMonitorControls();
                pollMonitor();
                return;
              }
              if (e.target.closest('#monitorPause')) {
                state2.paused = !state2.paused;
                saveMonitorPrefs();
                if (state2.paused) { stopMonitorTimer(); state2.seq += 1; state2.inFlight = false; }
                else { pollMonitor(); startMonitorTimer(); }
                syncMonitorControls();
                return;
              }
              if (e.target.closest('#monitorRefresh')) {
                pollMonitor();
              }
            });
          }
          // The Pause and Refresh buttons live in the header, outside the controls row:
          // they get their own binding (once, with the rest).
          const pauseBtn = pane.querySelector('#monitorPause');
          if (pauseBtn) {
            pauseBtn.addEventListener('click', () => {
              state2.paused = !state2.paused;
              saveMonitorPrefs();
              if (state2.paused) { stopMonitorTimer(); state2.seq += 1; state2.inFlight = false; }
              else { pollMonitor(); startMonitorTimer(); }
              syncMonitorControls();
            });
          }
          const refreshBtn = pane.querySelector('#monitorRefresh');
          if (refreshBtn) {
            refreshBtn.addEventListener('click', () => { pollMonitor(); });
          }
          const bodyEl = pane.querySelector('#monitorBody');
          if (bodyEl) {
            bodyEl.addEventListener('click', (e) => {
              const detailBtn = e.target.closest('[data-monitor-card-detail]');
              if (detailBtn) {
                state2.cardDetail = Number(detailBtn.dataset.monitorCardDetail);
                renderMonitor();
                return;
              }
              if (e.target.closest('[data-monitor-card-back]')) {
                state2.cardDetail = null;
                renderMonitor();
              }
            });
          }
          document.addEventListener('visibilitychange', () => {
            if (document.hidden) onMonitorHidden();
            else if (monitorVisible()) onMonitorShown();
          });
          // A surface switch is the other way the page hides.
          new MutationObserver(() => {
            if (monitorVisible()) onMonitorShown();
            else onMonitorHidden();
          }).observe(pane, { attributes: true, attributeFilter: ['class'] });
        }
      }

      window.fllmMonitor = {
        poll: pollMonitor,
        render: renderMonitor,
        state: () => ({ paused: state2.paused, intervalS: state2.intervalS, rangeS: state2.rangeS, polls: state2.seq, points: state2.store ? [...state2.store.byKey.values()].reduce((a, e) => a + e.length, 0) : 0, hasSnap: Boolean(state2.snap), cardSort: state2.cardSort, cardDetail: state2.cardDetail, hideMachineName: state2.hideMachineName }),
        stop: onMonitorHidden,
        show: onMonitorShown,
      };
    }

    function rebuild_monitorModule() {
      // A language switch: the drawing functions are rebuilt (they close over `tr`), the
      // one state and its timer are untouched, and the buttons stay bound to that state.
      // The section itself lives in shell.html and is never removed.
      build_monitorModule();
      if (window.fllmMonitor) window.fllmMonitor.render();
    }
    if (!window.__fllmRebuildQueue) window.__fllmRebuildQueue = [];
    window.__fllmRebuildQueue.push(rebuild_monitorModule);
    build_monitorModule();
