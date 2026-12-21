// Phase-table editor for one motor (hip swing or winch): keyframes over the stride phase 0..1 (left leg;
// the right leg runs +0.5), the smoothed command curve exactly as played, live phase cursors, the actual
// joint angle of both legs over the last strides, and where each foot was loaded.
// Drag a point; double-click to add; right-click a point to delete.

import { curve } from '../core/gait.js';

const DEG = 57.29577951308232;

export class CurveEditor {
  constructor(box, { title, range, onChange, hint }) {
    this.range = range; // degrees [lo, hi]
    this.onChange = onChange;
    this.keys = [];
    this.smooth = 0.025;
    this.trace = [[], []]; // per leg [{ph, deg, loaded}]
    this.cursor = [0, 0.5];
    this.el = document.createElement('div');
    this.el.className = 'curvebox';
    this.el.innerHTML = `<div class="ttl"><span>${title}</span><span class="hint">${hint || ''}</span></div><canvas aria-label="${title} keyframe curve"></canvas>`
      + `<div class="cap"><i class="k-cmd"></i>command <i class="k-act"></i>actual, left <i class="k-act dash"></i>right <i class="k-foot"></i>foot on ground</div><details class="sub"><summary>Edit numbers</summary><table class="kt"></table></details>`;
    box.appendChild(this.el);
    this.cv = this.el.querySelector('canvas');
    this.table = this.el.querySelector('table');
    this.drag = -1;
    this._ac = new AbortController();
    const { signal } = this._ac;
    this.cv.addEventListener('mousedown', e => this._down(e), { signal });
    window.addEventListener('mousemove', e => this._move(e), { signal });
    window.addEventListener('mouseup', () => { if (this.drag >= 0) { this.drag = -1; this._commit(); } }, { signal });
    this.cv.addEventListener('dblclick', e => this._add(e), { signal });
    this.cv.addEventListener('contextmenu', e => { e.preventDefault(); this._del(e); }, { signal });
  }

  destroy() {
    this._ac.abort();
    this.el.remove();
  }

  set(keys, smooth) {
    this.keys = keys.map(k => [k[0], k[1]]);
    this.smooth = smooth;
    this._recurve();
    this._table();
  }

  _recurve() { this.c = curve(this.keys.length >= 2 ? this.keys : [[0, 0], [0.5, 0]], this.smooth); }

  _commit() { this._recurve(); this._table(); this.onChange(this.keys.map(k => [+k[0].toFixed(4), +k[1].toFixed(4)])); }

  _xy(e) {
    const r = this.cv.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  }
  _toPx(ph, rad) { const [lo, hi] = this.range; return [ph * this.W, this.H - ((rad * DEG - lo) / (hi - lo)) * this.H]; }
  _fromXY(x, y) { const [lo, hi] = this.range; return [Math.min(0.999, Math.max(0, x)), (lo + (1 - y) * (hi - lo)) / DEG]; }

  _hit(e) {
    const [x, y] = this._xy(e);
    let best = -1, bd = 1e9;
    this.keys.forEach((k, i) => { const [px, py] = this._toPx(k[0], k[1]); const d = Math.hypot(px / this.W - x, (py / this.H - y) * 0.6); if (d < bd) { bd = d; best = i; } });
    return bd < 0.04 ? best : -1;
  }
  _down(e) { if (e.button !== 0) return; this.drag = this._hit(e); }
  _move(e) {
    if (this.drag < 0) return;
    const [x, y] = this._xy(e);
    let [ph, v] = this._fromXY(x, y);
    const i = this.drag, k = this.keys;
    const lo = i > 0 ? k[i - 1][0] + 0.002 : 0, hi = i < k.length - 1 ? k[i + 1][0] - 0.002 : 0.999;
    ph = Math.min(hi, Math.max(lo, ph));
    k[i] = [ph, v];
    this._recurve();
    this.draw();
  }
  _add(e) {
    const [x, y] = this._xy(e);
    const [ph, v] = this._fromXY(x, y);
    this.keys.push([ph, v]);
    this.keys.sort((a, b) => a[0] - b[0]);
    this._commit();
  }
  _del(e) { const i = this._hit(e); if (i >= 0 && this.keys.length > 2) { this.keys.splice(i, 1); this._commit(); } }

  _table() {
    this.table.innerHTML = '<tr><td class="hint">phase</td><td class="hint">target °</td><td></td></tr>' + this.keys.map((k, i) =>
      `<tr><td><input type="number" step="0.01" min="0" max="0.999" data-i="${i}" data-f="0" value="${k[0].toFixed(3)}"></td>` +
      `<td><input type="number" step="1" data-i="${i}" data-f="1" value="${(k[1] * DEG).toFixed(1)}"></td>` +
      `<td><button data-del="${i}" title="delete">×</button></td></tr>`).join('') +
      '<tr><td colspan="3"><button data-add="1">Add keyframe</button></td></tr>';
    this.table.querySelectorAll('input').forEach(inp => inp.addEventListener('change', () => {
      const i = +inp.dataset.i, f = +inp.dataset.f, val = Number(inp.value);
      if (!Number.isFinite(val)) { this._table(); return; }
      this.keys[i][f] = f === 0 ? Math.min(0.999, Math.max(0, val)) : val / DEG;
      this.keys.sort((a, b) => a[0] - b[0]);
      this._commit();
    }));
    this.table.querySelectorAll('[data-del]').forEach(b => b.addEventListener('click', () => { if (this.keys.length > 2) { this.keys.splice(+b.dataset.del, 1); this._commit(); } }));
    this.table.querySelector('[data-add]').addEventListener('click', () => {
      const k = this.keys; let gi = 0, gap = 0;
      for (let i = 0; i < k.length; i++) { const n = i < k.length - 1 ? k[i + 1][0] : k[0][0] + 1; if (n - k[i][0] > gap) { gap = n - k[i][0]; gi = i; } }
      const ph = (k[gi][0] + gap / 2) % 1;
      const n = this.c[0].length;
      k.push([ph, this.c[0][Math.min(n - 1, Math.floor(ph * n))]]);
      k.sort((a, b) => a[0] - b[0]);
      this._commit();
    });
  }

  pushTrace(leg, ph, rad, loaded) {
    const tr = this.trace[leg];
    tr.push({ ph, deg: rad * DEG, loaded });
    if (tr.length > 260) tr.shift();
  }

  draw() {
    const cv = this.cv, dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    if (!W) return;
    const pw = Math.round(W * dpr), ph = Math.round(H * dpr);
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
    this.W = W; this.H = H;
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const [lo, hi] = this.range;
    const Y = deg => H - ((deg - lo) / (hi - lo)) * H;
    ctx.strokeStyle = '#e6e8eb'; ctx.lineWidth = 1; ctx.font = '10px "IBM Plex Mono", monospace'; ctx.fillStyle = '#7a828c';
    for (let p = 0; p <= 1.0001; p += 0.1) { ctx.beginPath(); ctx.moveTo(p * W, 0); ctx.lineTo(p * W, H); ctx.stroke(); }
    const step = (hi - lo) > 150 ? 45 : 30;
    for (let d = Math.ceil(lo / step) * step; d <= hi; d += step) { ctx.beginPath(); ctx.moveTo(0, Y(d)); ctx.lineTo(W, Y(d)); ctx.stroke(); ctx.fillText(`${d}°`, 2, Y(d) - 2); }
    ctx.strokeStyle = '#c3c8ce'; ctx.beginPath(); ctx.moveTo(0, Y(0)); ctx.lineTo(W, Y(0)); ctx.stroke();
    // foot loaded bands (bottom) from the actual traces
    [['#5f6670', H - 6], ['#aab1b9', H - 2]].forEach(([col, y], leg) => {
      ctx.fillStyle = col;
      for (const s of this.trace[leg]) if (s.loaded) ctx.fillRect(s.ph * W - 1, y - 2, 2, 3);
    });
    // actual traces (left solid blue, right dashed blue), right leg shown in its own phase
    [['rgba(33,86,217,0.55)', 0, []], ['rgba(33,86,217,0.55)', 1, [3, 3]]].forEach(([col, leg, dash]) => {
      ctx.strokeStyle = col; ctx.lineWidth = 1.3; ctx.setLineDash(dash); ctx.beginPath();
      let prev = null;
      for (const s of this.trace[leg]) {
        const x = s.ph * W, y = Y(s.deg);
        if (prev && Math.abs(s.ph - prev.ph) < 0.3) ctx.lineTo(x, y); else ctx.moveTo(x, y);
        prev = s;
      }
      ctx.stroke();
    });
    ctx.setLineDash([]);
    // command curve
    const cn = this.c[0].length;
    ctx.strokeStyle = '#1b1f24'; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 200; i++) { const ph = i / 200, v = this.c[0][Math.min(cn - 1, Math.floor(ph * cn))] * DEG; i ? ctx.lineTo(ph * W, Y(v)) : ctx.moveTo(ph * W, Y(v)); }
    ctx.stroke();
    // keyframes
    this.keys.forEach((k, i) => {
      const [x, y] = this._toPx(k[0], k[1]);
      ctx.fillStyle = i === this.drag ? '#1b1f24' : '#2156d9';
      ctx.beginPath(); ctx.arc(x, y, 5, 0, 2 * Math.PI); ctx.fill();
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
    });
    // phase cursors
    [['#2156d9', 0, []], ['#2156d9', 1, [4, 3]]].forEach(([col, leg, dash]) => {
      ctx.strokeStyle = col; ctx.setLineDash(dash); ctx.lineWidth = 1;
      const x = this.cursor[leg] * W; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    });
    ctx.setLineDash([]);
  }
}
