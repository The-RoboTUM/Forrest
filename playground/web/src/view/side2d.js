// 2D side view of one leg's cable network (like Figure 1 of the tendon notes), same colour meanings as 3D:
// blue = motor, amber -> red = tension, dashed grey = slack. Cables are named where they are loaded.

import { TENDONS, J as ROLE } from '../core/forrest.js';
import { TENDON_STYLE, JOINT_LIST, PAL, tensionColor, rgbCss } from './geom.js';

const FONT = '"IBM Plex Sans", system-ui, sans-serif';

export class Side2D {
  constructor(canvas) {
    this.c = canvas;
    this.ctx = canvas.getContext('2d');
    this.leg = 'l';
  }

  draw(sim, F) {
    const c = this.c, ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    const W = c.clientWidth, H = c.clientHeight;
    if (!W) return;
    const pw = Math.round(W * dpr), ph = Math.round(H * dpr);
    if (c.width !== pw || c.height !== ph) { c.width = pw; c.height = ph; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const L = F.legs[this.leg], j = L.joints, hip = j.hip.p;
    const S = (H - 34) / 1.45;
    const ox = W * 0.5, oy = 14;
    const P = p => [ox + (p[0] - hip[0]) * S, oy + (hip[2] - p[2]) * S];
    const gy = P([0, 0, sim.floorZ])[1];
    if (gy < H) { ctx.fillStyle = PAL.floor; ctx.fillRect(0, gy, W, H - gy); }
    const poly = (pts, col, w) => { ctx.strokeStyle = col; ctx.lineWidth = w; ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.beginPath(); pts.forEach((p, i) => { const [x, y] = P(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); };
    poly([j.hip.p, j.knee.p, j.ankle.p, j.mtp.p, j.toe.p, L.toeTip], 'rgba(215,219,224,0.35)', 9);
    poly([j.knee.p, j.kneeb.p], 'rgba(215,219,224,0.28)', 6);
    for (const p of L.pulleys) {
      const [x, y] = P(p.c);
      ctx.strokeStyle = '#aab1b9'; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(x, y, Math.max(2, p.r * S), 0, 2 * Math.PI); ctx.stroke();
    }
    { // winch spool: blue, with a rotation mark
      const [x, y] = P(j.winch.p), r = sim.spoolRadius * S, q = j.winch.q;
      ctx.strokeStyle = PAL.drive; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + r * Math.cos(-q - Math.PI / 2), y + r * Math.sin(-q - Math.PI / 2)); ctx.stroke();
    }
    const names = [];
    for (const t of TENDONS) {
      const T = L.tendons[t], st = TENDON_STYLE[t], slack = T.force <= 0.5;
      T.branches.forEach((br, bi) => {
        const f = t === 'gst' && bi === 1 ? 2 * T.force : T.force;
        ctx.setLineDash(slack ? [4, 4] : []);
        poly(br, slack ? PAL.slack : rgbCss(tensionColor(f, st.scale)), slack ? 1.2 : 2 + 4 * Math.min(1, Math.sqrt(f / st.scale)));
      });
      ctx.setLineDash([]);
      const f = t === 'gst' ? 2 * T.force : T.force;
      const br = T.branches[t === 'gst' ? T.branches.length - 1 : 0];
      if (br && f > 0.06 * st.scale) names.push({ p: P(br[Math.floor(br.length / 2)]), text: `${st.name} ${f.toFixed(0)} N` });
    }
    if (L.spring) {
      const sp = L.spring, len = Math.max(0.03, 0.13 - 1.2 * sp.stretch);
      const a = P(sp.a), b = P([sp.a[0] + sp.dir[0] * len, 0, sp.a[2] + sp.dir[2] * len]);
      const dx = b[0] - a[0], dy = b[1] - a[1], l = Math.hypot(dx, dy) || 1, nx = -dy / l, ny = dx / l;
      ctx.strokeStyle = sp.force > 0.5 ? rgbCss(tensionColor(sp.force, TENDON_STYLE.gst.scale)) : PAL.slack;
      ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(...a);
      for (let i = 1; i <= 14; i++) { const f = i / 14, s = (i % 2 ? 1 : -1) * 6; ctx.lineTo(a[0] + dx * f + nx * s, a[1] + dy * f + ny * s); }
      ctx.stroke();
      if (sp.force > 100) names.push({ p: b, text: `spring ${sp.energy.toFixed(0)} J` });
    }
    for (const jd of JOINT_LIST) {
      const J = j[jd.key], dr = L.drivers[jd.key];
      const [x, y] = P(J.p);
      let col, rad;
      if (jd.motor) { const x0 = Math.min(1, Math.abs(dr.parts.motor) / sim.jointPeak(ROLE[jd.key](this.leg))); col = PAL.drive; rad = 4.5 + 5 * x0; }
      else { const tendon = !!TENDON_STYLE[dr.dominant]; col = tendon ? rgbCss(tensionColor(dr.torque * 25, TENDON_STYLE[dr.dominant].scale)) : '#aab1b9'; rad = 3.5 + 4 * Math.min(1, dr.torque / 60); }
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, rad, 0, 2 * Math.PI); ctx.fill();
      ctx.strokeStyle = '#16181b'; ctx.lineWidth = 1; ctx.stroke();
    }
    const leg = this.leg === 'l' ? 0 : 1, fz = sim.footF[leg][2], fx = sim.footF[leg][0];
    if (fz > 5) {
      const fxp = Number.isFinite(sim.footX[leg]) ? sim.footX[leg] : L.toeTip[0];
      const [x, y] = P([fxp, 0, sim.floorZ]);
      ctx.strokeStyle = '#d7dbe0'; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + fx * 0.1, y - fz * 0.1); ctx.stroke();
      names.push({ p: [x + 4, y - 8], text: `ground ${fz.toFixed(0)} N` });
    }
    ctx.font = `500 10.5px ${FONT}`;
    for (const n of names) {
      const w = ctx.measureText(n.text).width + 8;
      ctx.fillStyle = 'rgba(22,24,27,0.8)'; ctx.fillRect(n.p[0] + 6, n.p[1] - 8, w, 15);
      ctx.fillStyle = '#f2f4f6'; ctx.fillText(n.text, n.p[0] + 10, n.p[1] + 3);
    }
  }
}
