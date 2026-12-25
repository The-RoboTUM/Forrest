// Dev-only slow-motion frame capture: posts composite frames to vite.config.js `/__capture`.

import { $ } from './dom.js';

export async function captureWatch(ctx, { slow = 10, fps = 30, id } = {}) {
  const { app } = ctx;
  const w = app.watch;
  if (!w) throw new Error('watch a recording first');
  const rec = w.rec;
  id = (id || rec.title).replace(/[^\w.-]+/g, '_').slice(0, 80) + `_x${slow}`;
  app.playing = false; ctx.updatePlay();
  app.plots.clear(); app.runner.events.reset(); $('#eventlog ol').innerHTML = ''; w.lastSample = -1; w.prevT = 0;
  const dt = 1 / (fps * slow), n = Math.floor(rec.duration / dt) + 1;
  app.captureWin = Math.min(6, Math.max(1, rec.duration));
  const qid = encodeURIComponent(id);
  const post = async (url, body) => {
    const res = await fetch(url, { method: 'POST', body });
    if (!res.ok) throw new Error(`capture POST ${res.status}`);
  };
  try {
    await post(`/__capture?id=${qid}&meta=1`, JSON.stringify({ title: rec.title, slow, fps, frames: n, duration_s: rec.duration }));
    for (let k = 0; k < n; k++) {
      w.t = Math.min(k * dt, rec.duration); w.dirty = true;
      ctx.watchFrame(0);
      ctx.refreshFrame(true);
      app.scene.render();
      await new Promise(r => setTimeout(r, 0));
      app.scene.render();
      const blob = await captureComposite(ctx, slow);
      await post(`/__capture?id=${qid}&k=${k}`, blob);
    }
    return { id, frames: n };
  } finally {
    app.captureWin = null;
  }
}

function captureComposite(ctx, slow) {
  const { app } = ctx;
  const view = app.scene.el, vr = view.getBoundingClientRect();
  const gl = app.scene.renderer.domElement, sx = gl.width / vr.width;
  const plotC = !$('#drawer').hidden && !$('#plots').hidden ? $('#plots .u-wrap canvas') : null;
  const pr = plotC?.getBoundingClientRect();
  const hh = Math.round(26 * sx), W = gl.width, Hv = gl.height, Hp = plotC ? Math.round((pr.height + 18) * sx) : 0;
  const c = document.createElement('canvas');
  c.width = W; c.height = hh + Hv + Hp;
  const x = c.getContext('2d');
  x.fillStyle = '#16181b'; x.fillRect(0, 0, c.width, c.height);
  x.fillStyle = '#e8eaed'; x.font = `${Math.round(13 * sx)}px "IBM Plex Sans", sans-serif`;
  x.fillText(`${app.watch.rec.title}   t = ${app.sim.time.toFixed(3)} s   vx = ${app.sim.vx.toFixed(2)} m/s   shown at ${(1 / slow).toFixed(2)}×`, 8 * sx, 18 * sx);
  x.drawImage(gl, 0, hh);
  x.drawImage(app.scene.labelCanvas, 0, hh, W, Hv);
  const sc = $('#side2d');
  if (sc && !$('#sidecard').hidden) {
    const r = $('#sidecard').getBoundingClientRect(), rc = sc.getBoundingClientRect();
    x.fillStyle = 'rgba(30,33,37,0.92)';
    x.fillRect((r.left - vr.left) * sx, hh + (r.top - vr.top) * sx, r.width * sx, r.height * sx);
    x.fillStyle = '#c8cdd2'; x.font = `${Math.round(11 * sx)}px "IBM Plex Sans", sans-serif`;
    x.fillText('Side view', (r.left - vr.left + 8) * sx, hh + (r.top - vr.top + 14) * sx);
    x.drawImage(sc, (rc.left - vr.left) * sx, hh + (rc.top - vr.top) * sx, rc.width * sx, rc.height * sx);
  }
  if (plotC) {
    const y0 = hh + Hv;
    x.drawImage(plotC, 0, y0, pr.width * sx, pr.height * sx);
    const def = app.plots.defs[app.plots.active];
    let lx = 8 * sx;
    x.font = `${Math.round(11 * sx)}px "IBM Plex Sans", sans-serif`;
    for (const s of def.series) {
      x.fillStyle = s.stroke; x.fillRect(lx, y0 + (pr.height + 6) * sx, 14 * sx, 3 * sx); lx += 18 * sx;
      x.fillStyle = '#c8cdd2'; x.fillText(s.label, lx, y0 + (pr.height + 11) * sx); lx += x.measureText(s.label).width + 14 * sx;
    }
    x.fillText(`${def.title} (${def.unit})`, lx + 10 * sx, y0 + (pr.height + 11) * sx);
    const evs = [...document.querySelectorAll('#eventlog ol li')].slice(0, 9).map(li => li.textContent.trim().replace(/^([\d.]+ s)/, '$1   '));
    x.fillStyle = '#c8cdd2';
    evs.forEach((t, i) => x.fillText(t.slice(0, 48), pr.width * sx + 12 * sx, y0 + (16 + 15 * i) * sx));
  }
  return new Promise(res => c.toBlob(res, 'image/jpeg', 0.9));
}
