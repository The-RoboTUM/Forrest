// Gait timeline: the same keyframe tables as the curve editors, shown as blocks over one stride.
// Each block is one move of one motor: "to 48° at 340 °/s" or "hold 48°", sized by its duration.
// A block faster than the motor's no-load speed is outlined red. Drag a block edge to retime it;
// click a block to set its end angle or duration, split it, or remove its end point.

const DEG = 57.29577951308232;
const FONT = '"IBM Plex Sans", system-ui, sans-serif';
const MONO = '"IBM Plex Mono", monospace';

export class Timeline {
  /** getMaxSpeed(kind) -> the motor's no-load speed in rad/s (from robot.json, via the sim). */
  constructor(el, { getKeys, getT, onChange, getCursor, getFeet, getEvents, getMaxSpeed }) {
    Object.assign(this, { el, getKeys, getT, onChange, getCursor, getFeet, getEvents, getMaxSpeed });
    el.innerHTML = '<canvas aria-label="Gait timeline"></canvas><div class="tlpop" hidden></div><p class="tlhint">Each block is one move: drag an edge to retime it, click it to change it. The right leg plays the same blocks half a stride later. Red outline = faster than the motor can turn (its no-load speed).</p>';
    this.cv = el.querySelector('canvas');
    this.pop = el.querySelector('.tlpop');
    this.rows = [];
    this.drag = null;
    this.cv.addEventListener('pointerdown', e => this._down(e));
    this.cv.addEventListener('pointermove', e => this._move(e));
    window.addEventListener('pointerup', () => this._up());
  }

  _layout() {
    const W = this.cv.clientWidth, H = this.cv.clientHeight;
    const left = 110, top = 34, feetH = 26, rowH = Math.max(30, Math.min(48, (H - top - feetH - 16) / 4));
    this.geo = { W, H, left, top, feetH, rowH, plotW: W - left - 14 };
    const rows = [['hip', 'l', 'Left hip'], ['winch', 'l', 'Left winch'], ['hip', 'r', 'Right hip'], ['winch', 'r', 'Right winch']];
    this.rows = rows.map(([kind, side, label], i) => ({ kind, side, label, y: top + feetH + 8 + i * rowH, h: rowH - 6, editable: side === 'l' }));
  }

  _x(ph) { return this.geo.left + ph * this.geo.plotW; }
  _ph(x) { return (x - this.geo.left) / this.geo.plotW; }

  /** blocks of one motor: [{i, a, b (phases, b may exceed 1), from, to (rad)}] */
  _blocks(kind) {
    const k = this.getKeys(kind), out = [];
    for (let i = 0; i < k.length; i++) {
      const n = k[(i + 1) % k.length];
      out.push({ i, a: k[i][0], b: i + 1 < k.length ? n[0] : n[0] + 1, from: k[i][1], to: n[1] });
    }
    return out;
  }

  draw() {
    const cv = this.cv, dpr = window.devicePixelRatio || 1;
    if (!cv.clientWidth) return;
    if (cv.width !== Math.round(cv.clientWidth * dpr) || cv.height !== Math.round(cv.clientHeight * dpr)) { cv.width = Math.round(cv.clientWidth * dpr); cv.height = Math.round(cv.clientHeight * dpr); }
    this._layout();
    const { W, H, left, top, feetH, plotW } = this.geo, T = this.getT();
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    // time ruler
    ctx.font = `11px ${MONO}`; ctx.fillStyle = '#9aa3ad'; ctx.strokeStyle = '#3a3f45'; ctx.lineWidth = 1;
    for (let p = 0; p <= 1.0001; p += 0.1) {
      const x = this._x(p);
      ctx.beginPath(); ctx.moveTo(x, top - 6); ctx.lineTo(x, H - 4); ctx.stroke();
      ctx.fillText(`${(p * T * 1000).toFixed(0)} ms`, x + 3, top - 10);
    }
    ctx.font = `500 12px ${FONT}`; ctx.fillStyle = '#e9ecef';
    ctx.fillText(`One stride, ${(T * 1000).toFixed(0)} ms`, 8, 14);
    // feet lane
    ctx.fillStyle = '#9aa3ad'; ctx.font = `12px ${FONT}`;
    ctx.fillText('Feet on ground', 8, top + 16);
    const feet = this.getFeet?.() || [[], []];
    feet.forEach((tr, leg) => {
      ctx.fillStyle = leg ? '#6b7280' : '#c8cdd2';
      for (const s of tr) if (s.loaded) ctx.fillRect(this._x(s.ph) - 1, top + 2 + leg * 11, 2.5, 8);
    });
    for (const e of this.getEvents?.() || []) {
      ctx.fillStyle = e.color;
      const x = this._x(e.ph);
      ctx.beginPath(); ctx.moveTo(x, top + feetH - 2); ctx.lineTo(x - 4, top + feetH + 5); ctx.lineTo(x + 4, top + feetH + 5); ctx.fill();
    }
    // rows
    for (const r of this.rows) {
      ctx.font = `${r.editable ? 600 : 400} 12.5px ${FONT}`;
      ctx.fillStyle = r.editable ? '#e9ecef' : '#9aa3ad';
      ctx.fillText(r.label, 8, r.y + r.h / 2 + 4);
      const shift = r.side === 'r' ? 0.5 : 0;
      for (const b of this._blocks(r.kind)) {
        for (const wrap of [0, -1, 1]) {
          const a = b.a + shift + wrap, z = b.b + shift + wrap;
          if (z <= 0 || a >= 1) continue;
          this._block(ctx, r, b, Math.max(0, a), Math.min(1, z), a, z, T);
        }
      }
    }
    // cursor
    const c = this.getCursor?.();
    if (c != null && c >= 0) {
      ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5;
      const x = this._x(c);
      ctx.beginPath(); ctx.moveTo(x, top - 4); ctx.lineTo(x, H - 4); ctx.stroke();
    }
  }

  _block(ctx, r, b, a, z, a0, z0, T) {
    const x0 = this._x(a), x1 = this._x(z), y = r.y, h = r.h;
    const dur = (b.b - b.a) * T, d = (b.to - b.from) * DEG, speed = Math.abs(d) / Math.max(dur, 1e-6);
    const hold = Math.abs(d) < 1;
    const vmax = this.getMaxSpeed(r.kind) * DEG;
    const fast = speed > vmax;
    const x = Math.min(1, speed / vmax);
    ctx.globalAlpha = r.editable ? 1 : 0.55;
    ctx.fillStyle = hold ? '#3a3f45' : `rgba(91,140,255,${0.25 + 0.6 * x})`;
    ctx.fillRect(x0 + 1, y, Math.max(1, x1 - x0 - 2), h);
    if (fast) { ctx.strokeStyle = '#ff3355'; ctx.lineWidth = 2; ctx.strokeRect(x0 + 2, y + 1, Math.max(1, x1 - x0 - 4), h - 2); }
    // shape of the move (from -> to) as a thin line
    ctx.strokeStyle = 'rgba(255,255,255,0.7)'; ctx.lineWidth = 1.2;
    const yv = v => y + h - 4 - (h - 8) * (r.kind === 'hip' ? (v * DEG + 60) / 160 : (v * DEG + 200) / 240);
    ctx.beginPath(); ctx.moveTo(this._x(a0 < 0 ? 0 : a), yv(b.from + (b.to - b.from) * ((a - a0) / (z0 - a0)))); ctx.lineTo(x1, yv(b.from + (b.to - b.from) * ((z - a0) / (z0 - a0)))); ctx.stroke();
    // label, only if it fits
    ctx.font = `500 11.5px ${FONT}`;
    const text = hold ? `hold ${(b.to * DEG).toFixed(0)}°` : `→ ${(b.to * DEG).toFixed(0)}° · ${speed.toFixed(0)}°/s`;
    if (ctx.measureText(text).width + 10 < x1 - x0) { ctx.fillStyle = fast ? '#ffb3c0' : '#f2f4f6'; ctx.fillText(text, x0 + 6, y + 14); }
    ctx.globalAlpha = 1;
  }

  _hit(e) {
    const rct = this.cv.getBoundingClientRect(), x = e.clientX - rct.left, y = e.clientY - rct.top;
    const row = this.rows.find(r => y >= r.y && y <= r.y + r.h && r.editable);
    if (!row) return null;
    const k = this.getKeys(row.kind);
    for (let i = 0; i < k.length; i++) if (Math.abs(this._x(k[i][0]) - x) < 6) return { row, edge: i, x };
    const ph = this._ph(x);
    const blocks = this._blocks(row.kind);
    const blk = blocks.find(b => (ph >= b.a && ph < b.b) || (ph + 1 >= b.a && ph + 1 < b.b));
    return blk ? { row, block: blk, x, y } : null;
  }

  _down(e) {
    const h = this._hit(e);
    this.pop.hidden = true;
    if (!h) return;
    if (h.edge != null) { this.drag = { row: h.row, i: h.edge }; this.cv.setPointerCapture(e.pointerId); return; }
    this._edit(h.row, h.block, h.x, h.y);
  }

  _move(e) {
    const h = this.drag ? null : this._hit(e);
    this.cv.style.cursor = this.drag || h?.edge != null ? 'ew-resize' : h ? 'pointer' : 'default';
    if (!this.drag) return;
    const rct = this.cv.getBoundingClientRect();
    const k = this.getKeys(this.drag.row.kind).map(x => [...x]), i = this.drag.i;
    const lo = i > 0 ? k[i - 1][0] + 0.005 : 0, hi = i < k.length - 1 ? k[i + 1][0] - 0.005 : 0.999;
    k[i][0] = +Math.min(hi, Math.max(lo, this._ph(e.clientX - rct.left))).toFixed(4);
    this.onChange(this.drag.row.kind, k);
  }

  _up() { this.drag = null; }

  _edit(row, b, x, y) {
    const T = this.getT(), k = this.getKeys(row.kind);
    const end = (b.i + 1) % k.length;
    const p = this.pop;
    p.hidden = false;
    p.style.left = `${Math.min(x, this.geo.W - 240)}px`;
    p.style.top = `${Math.min(y + 8, this.geo.H - 150)}px`;
    p.innerHTML = `<div class="t">${row.label}: move ${b.i + 1} of ${k.length}</div>
      <label>End angle <input type="number" class="ang" step="1" value="${(b.to * DEG).toFixed(1)}"> °</label>
      <label>Duration <input type="number" class="dur" step="5" min="5" value="${((b.b - b.a) * T * 1000).toFixed(0)}"> ms</label>
      <div class="btns"><button class="split">Split in two</button><button class="del">Remove end point</button><button class="close">Done</button></div>`;
    const apply = () => {
      const keys = this.getKeys(row.kind).map(q => [...q]);
      keys[end][1] = +p.querySelector('.ang').value / DEG;
      const dur = Math.max(5, +p.querySelector('.dur').value) / 1000 / T;
      if (end > b.i) { // end point is inside the table: move it, keep order
        const hi = end < keys.length - 1 ? keys[end + 1][0] - 0.005 : 0.999;
        keys[end][0] = +Math.min(hi, keys[b.i][0] + dur).toFixed(4);
      }
      this.onChange(row.kind, keys);
    };
    p.querySelector('.ang').onchange = apply;
    p.querySelector('.dur').onchange = apply;
    p.querySelector('.split').onclick = () => {
      const keys = this.getKeys(row.kind).map(q => [...q]);
      const mid = ((b.a + b.b) / 2) % 1;
      keys.push([+mid.toFixed(4), (b.from + b.to) / 2]);
      keys.sort((q, r) => q[0] - r[0]);
      this.onChange(row.kind, keys);
      p.hidden = true;
    };
    p.querySelector('.del').onclick = () => {
      const keys = this.getKeys(row.kind).map(q => [...q]);
      if (keys.length > 2) { keys.splice(end, 1); this.onChange(row.kind, keys); }
      p.hidden = true;
    };
    p.querySelector('.close').onclick = () => { p.hidden = true; };
  }
}
