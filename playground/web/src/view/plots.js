// One chart at a time (tabs), sampled every 2 ms physics step, with snap / touchdown markers.

import uPlot from 'uplot';
import 'uplot/dist/uPlot.min.css';
import { tendonStyle } from './geom.js';
import { EVENT_STYLE } from '../core/events.js';

const WINDOW = 6;
const CAP = 11000; // 2 ms samples: 22 s, a little more than the step history
// series colours only need to tell lines apart inside one chart
const SERIES = ['#5b8cff', '#ffc838', '#ff7a1a', '#c8cdd2', '#9c7bd9', '#4fb8a7'];

export class Plots {
  constructor(el, tabsEl, tendons, extra = []) {
    this.el = el;
    this.extra = extra; // [{ title, el }] extra drawer tabs shown instead of the chart
    this.tabsEl = tabsEl;
    this.leg = 'l';
    this.events = [];
    this.active = 0;
    this.defs = [
      { id: 'ten', title: 'Cable tension', unit: 'N', series: tendons.map((t, i) => ({ label: `${tendonStyle(t).name} ${tendonStyle(t).full}`, stroke: SERIES[i % SERIES.length] })),
        get: (sim, s) => tendons.map(t => sim.ten[`${s}_${t}`]?.force ?? 0) },
      { id: 'mot', title: 'Motor torque', unit: 'N·m', series: [
          { label: 'hip', stroke: SERIES[0] }, { label: 'hip limit', stroke: '#5b8cff80', dash: [4, 3] },
          { label: 'winch', stroke: SERIES[1] }, { label: 'winch limit', stroke: '#ffc83880', dash: [4, 3] }],
        get: (sim, s) => {
          const jh = sim.roles.hip(s), jw = sim.roles.winch(s);
          const th = sim.jointTorque(jh), tw = sim.jointTorque(jw);
          return [th, Math.sign(th || 1) * sim.jointLimit(jh), tw, Math.sign(tw || 1) * sim.jointLimit(jw)];
        } },
      { id: 'ang', title: 'Joint angles', unit: '°', series: ['hip', 'winch', 'knee', 'ankle', 'toe base', 'toe'].map((l, i) => ({ label: l, stroke: SERIES[i] })),
        get: (sim, s) => ['hip', 'winch', 'knee', 'ankle', 'mtp', 'toe'].map(k => sim.q(sim.roles[k](s)) * 57.2958) },
      { id: 'gnd', title: 'Ground and speed', unit: 'N', series: [
          { label: 'left foot', stroke: SERIES[0] }, { label: 'right foot', stroke: SERIES[1] },
          { label: 'speed (m/s)', stroke: '#f2f4f6', scale: 'v' }, { label: 'base height (m)', stroke: '#8a9199', scale: 'v' }],
        get: sim => [sim.footF[0][2], sim.footF[1][2], sim.vx, sim.height] },
      // only filled while watching a recording made with rig helpers (run_on_warpsim.py --helpers); a gait that runs
      // on its own keeps both near zero on average
      { id: 'rig', title: 'Rig helpers', unit: 'N / N·m', series: [
          { label: 'speed helper (N)', stroke: SERIES[0] }, { label: 'pitch helper (N·m)', stroke: SERIES[2] },
          { label: 'body weight (N)', stroke: '#8a919980', dash: [4, 3] }],
        get: sim => sim.rigHelpers ?? [NaN, NaN, NaN] },
    ];
    this.T = new Float64Array(CAP);
    this.buf = {
      l: this.defs.map(d => d.series.map(() => new Float64Array(CAP))),
      r: this.defs.map(d => d.series.map(() => new Float64Array(CAP))),
    };
    this.n = 0;
    this._lastTEnd = undefined;
    this._lastWin = WINDOW;
    this._tabs();
    this.build();
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(el);
  }

  destroy() {
    this.ro?.disconnect();
    this.plot?.destroy();
    this.plot = null;
  }

  _tabs() {
    this.tabsEl.innerHTML = [...this.defs, ...this.extra].map((d, i) => `<button role="tab" data-i="${i}" aria-selected="${i === this.active}">${d.title}</button>`).join('');
    this.tabsEl.querySelectorAll('button').forEach(b => b.onclick = () => this.show(+b.dataset.i));
  }

  show(i) {
    this.active = i;
    const ex = i >= this.defs.length;
    this.el.hidden = ex;
    this.extra.forEach((x, k) => { x.el.hidden = !(ex && k === i - this.defs.length); });
    this._syncTabs();
    if (!ex) { this.build(); this.redraw(); }
  }

  _syncTabs() {
    this.tabsEl.querySelectorAll('button').forEach(b => b.setAttribute('aria-selected', String(+b.dataset.i === this.active)));
  }

  build() {
    if (this.active >= this.defs.length) return;
    this.plot?.destroy();
    this.plot = null;
    this.el.innerHTML = '';
    const def = this.defs[this.active];
    const scales = { x: { time: false }, y: {} };
    const ax = { stroke: '#9aa3ad', grid: { stroke: '#383d43' }, ticks: { stroke: '#383d43' }, font: '11px "IBM Plex Mono", monospace' };
    const axes = [{ ...ax, size: 24 }, { ...ax, size: 46, label: def.unit, labelSize: 14, labelFont: '11px "IBM Plex Sans", sans-serif' }];
    if (def.series.some(s => s.scale === 'v')) { scales.v = {}; axes.push({ ...ax, scale: 'v', side: 1, grid: { show: false }, size: 36 }); }
    this.plot = new uPlot({
      width: Math.max(200, this.el.clientWidth), height: Math.max(80, this.el.clientHeight - 28), scales, axes,
      legend: { live: false }, cursor: { drag: { x: false, y: false } },
      series: [{ label: 'time (s)' }, ...def.series.map(s => ({ label: s.label, stroke: s.stroke, width: 1.5, dash: s.dash, scale: s.scale || 'y', points: { show: false } }))],
      hooks: { draw: [u => this._markers(u)] },
    }, [[], ...def.series.map(() => [])], this.el);
  }

  setLeg(leg) {
    this.leg = leg;
    this.redraw(this._lastTEnd, this._lastWin);
  }
  resize() { if (this.plot && this.el.clientWidth) this.plot.setSize({ width: this.el.clientWidth, height: Math.max(80, this.el.clientHeight - 28) }); }
  clear() { this.n = 0; this.events = []; this.redraw(); }

  sample(sim) {
    // drop the oldest fifth at once when full (shifting every sample would cost O(CAP) per step)
    if (this.n === CAP) {
      const k = Math.floor(CAP / 5);
      this.T.copyWithin(0, k);
      for (const s of ['l', 'r']) for (const b of this.buf[s]) for (const a of b) a.copyWithin(0, k);
      this.n -= k;
    }
    const i = this.n++;
    this.T[i] = sim.time;
    this.defs.forEach((def, di) => {
      for (const s of ['l', 'r']) {
        const vals = def.get(sim, s);
        for (let k = 0; k < vals.length; k++) this.buf[s][di][k][i] = vals[k];
      }
    });
  }

  /** Forget samples after time t (the run continues from t on a new branch). */
  truncate(t) {
    const T = this.T;
    let n = this.n;
    while (n > 0 && T[n - 1] > t + 1e-9) n--;
    this.n = n;
    this.events = this.events.filter(e => e.t <= t + 1e-9);
  }

  addEvents(evs) {
    for (const e of evs) if (['dft_release', 'toe_snap', 'touchdown'].includes(e.type)) this.events.push(e);
    if (this.events.length > 300) this.events.splice(0, this.events.length - 300);
  }

  /** Show the window ending at tEnd (the displayed moment); slower playback = shorter window = finer detail. */
  redraw(tEnd, window = WINDOW) {
    this._lastTEnd = tEnd;
    this._lastWin = window;
    if (!this.plot || !this.el.offsetParent || this.active >= this.defs.length) return;
    const n = this.n, di = this.active, T = this.T;
    if (!n) { this.plot.setData([[], ...this.defs[di].series.map(() => [])]); return; }
    tEnd ??= T[n - 1];
    const find = t => { let lo = 0, hi = n; while (lo < hi) { const m = (lo + hi) >> 1; if (T[m] < t) lo = m + 1; else hi = m; } return lo; };
    const i0 = find(tEnd - window), i1 = Math.min(n, find(tEnd + 1e-9) + 1);
    const legBuf = this.buf[this.leg]?.[di] || this.buf.l[di];
    this.plot.setData([T.subarray(i0, i1), ...legBuf.map(a => a.subarray(i0, i1))], false);
    this.plot.setScale('x', { min: tEnd - window, max: tEnd });
  }

  _markers(u) {
    const ctx = u.ctx, { top, height } = u.bbox;
    const x0 = u.scales.x.min, x1 = u.scales.x.max;
    ctx.save();
    for (const e of this.events) {
      if (e.t < x0 || e.t > x1) continue;
      if (e.type !== 'touchdown' && e.side !== this.leg) continue;
      const x = u.valToPos(e.t, 'x', true), big = e.type !== 'touchdown';
      ctx.strokeStyle = EVENT_STYLE[e.type].color;
      ctx.globalAlpha = big ? 0.85 : 0.25;
      ctx.lineWidth = big ? 1.5 * devicePixelRatio : devicePixelRatio;
      ctx.setLineDash(!big && e.side === 'r' ? [3, 3] : []);
      ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + height); ctx.stroke();
    }
    ctx.restore();
  }
}
