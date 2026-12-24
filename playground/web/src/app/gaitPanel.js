// Gait tab: Hand-made keyframe table editor + shaping + import/export, and Recorded run (Watch / Replay / Extract).

import { gaitDefaults } from '../core/gait.js';
import { RecordingSource, strideToGait } from '../core/recording.js';
import { CurveEditor } from '../ui/curveEditor.js';
import { $, el, makeOption, slider, section, defaultShape, effectiveGait, applyEditedCurve } from './dom.js';
import { captureWatch } from './capture.js';

export function buildGaitTab(ctx) {
  const { app, A } = ctx;
  app.editors?.forEach(e => e.destroy());
  app.editors = [];
  app.syncShapeSliders = null;
  const box = $('#tab-gait');
  box.innerHTML = '';

  const src = el('<div class="seg wide" role="radiogroup" aria-label="Motion source"><button data-src="table">Hand-made table</button><button data-src="recording">Recorded run</button></div>');
  box.appendChild(src);
  src.querySelectorAll('button').forEach(b => {
    b.setAttribute('aria-pressed', String(b.dataset.src === app.source));
    b.onclick = () => {
      if (app.source === b.dataset.src) return;
      ctx.unfreeze();
      if (app.runMode === 'watch') ctx.stopWatch({ rebuildGait: false });
      if (app.runMode === 'gait' || app.runMode === 'replay') ctx.stopGait();
      app.source = b.dataset.src;
      buildGaitTab(ctx);
    };
  });
  if (app.source === 'recording') { buildRecordingPanel(ctx, box); return; }

  box.appendChild(el('<p class="lead">A gait is a loop: for each point of the stride (phase 0 → 1) the hip and the winch get a target. The right leg plays the same loop half a stride later.</p>'));
  box.appendChild(el('<button class="bigtoggle primary" id="gaitBtn"></button>'));

  const groups = {};
  for (const name of Object.keys(A.gaits)) (groups[name.replace(/[a-z]$/, '')] ||= []).push(name);
  const pre = el('<div class="sl" style="grid-template-columns:auto minmax(0,1fr) auto"><label for="preset">Start from</label><select id="preset" style="width:100%"></select><button id="loadPreset">Load</button></div>');
  const preSel = pre.querySelector('#preset');
  for (const [grpName, names] of Object.entries(groups)) {
    const og = document.createElement('optgroup');
    og.label = grpName;
    for (const n of names) og.appendChild(makeOption(n, n, n === app.gaitName));
    preSel.appendChild(og);
  }
  box.appendChild(pre);
  box.appendChild(el('<p class="lead" style="margin-top:-2px">Keyframe gait tables built into the bundle. Loading restarts the run.</p>'));
  $('#gaitBtn').onclick = () => (app.runMode === 'gait' ? ctx.stopGait() : ctx.startGait());
  $('#loadPreset').onclick = () => { ctx.setGaitFromPreset(preSel.value); buildGaitTab(ctx); ctx.resetSim(); };

  slider(box, { label: 'Stride time', min: 0.4, max: 1.6, step: 0.01, value: app.gait.T, fmt: v => `${v.toFixed(2)} s`, oninput: v => { app.gait.T = v; ctx.gaitChanged(); } });
  const ed = el('<div id="editors"></div>');
  box.appendChild(ed);
  app.editors = [
    new CurveEditor(ed, { title: 'Hip', range: [-60, 100], hint: '+ = leg forward', onChange: k => { applyEditedCurve(app, 'hip', k); ctx.gaitChanged(); } }),
    new CurveEditor(ed, { title: 'Winch', range: [-200, 40], hint: 'down = cable pulls, leg folds', onChange: k => { applyEditedCurve(app, 'winch', k); ctx.gaitChanged(); } }),
  ];
  box.appendChild(el('<p class="lead">Drag a point to change it, double-click to add one, right-click to remove one. <button class="link" id="openTimeline">Open as a timeline</button> to see each move as a block with its speed.</p>'));
  $('#openTimeline').onclick = () => ctx.openDrawer('timeline');

  const sh = section(box, 'Quick shaping', 'scale the curves');
  const shapeCtrls = {};
  const shs = (label, k, rng, fmt) => {
    shapeCtrls[k] = slider(sh, { label, ...rng, value: app.shape[k], fmt, oninput: v => { app.shape[k] = v; ctx.gaitChanged(); } });
  };
  shs('Hip swing size', 'hipScale', { min: 0.3, max: 1.8, step: 0.01 }, v => `${v.toFixed(2)}×`);
  shs('Hip lean', 'hipOffset', { min: -30, max: 30, step: 0.5 }, v => `${v.toFixed(1)}°`);
  shs('Winch fold depth', 'winchDepth', { min: 0, max: 1.6, step: 0.01 }, v => `${v.toFixed(2)}×`);
  shs('Winch timing', 'winchShift', { min: -0.2, max: 0.2, step: 0.005 }, v => `${v >= 0 ? '+' : ''}${v.toFixed(3)}`);
  app.syncShapeSliders = () => { for (const [k, ctrl] of Object.entries(shapeCtrls)) ctrl.set(app.shape[k]); };
  const bake = el('<div class="btns"><button>Write into the curves</button></div>');
  bake.querySelector('button').onclick = () => {
    const g = effectiveGait(app.gait, app.shape, app);
    app.gait.hip = g.hip; app.gait.winch = g.winch;
    app.shape = defaultShape();
    buildGaitTab(ctx);
    ctx.gaitChanged();
  };
  sh.appendChild(bake);

  const tm = section(box, 'Start-up and timing', 'ramp, running start, damping');
  const g = app.gait;
  slider(tm, { label: 'First stride time', min: 0.4, max: 2, step: 0.01, value: g.T_start, fmt: v => `${v.toFixed(2)} s`, oninput: v => { g.T_start = v; ctx.gaitChanged(); } });
  slider(tm, { label: 'Ramp-up', min: 0, max: 8, step: 0.5, value: g.ramp_cycles, fmt: v => `${v} strides`, oninput: v => { g.ramp_cycles = v; ctx.gaitChanged(); } });
  slider(tm, { label: 'Hip damping', min: 0.5, max: 8, step: 0.1, value: g.hip_kd_scale, fmt: v => `${v.toFixed(1)}×`, oninput: v => { g.hip_kd_scale = v; ctx.gaitChanged(); } });
  slider(tm, { label: 'Curve smoothing', min: 0, max: 0.08, step: 0.001, value: g.smooth, fmt: v => v.toFixed(3), oninput: v => { g.smooth = v; ctx.gaitChanged(); } });
  if (g.launch) {
    tm.appendChild(el(`<label class="sl" style="grid-template-columns:auto 1fr"><input type="checkbox" id="launchOn" ${app.launchOn ? 'checked' : ''}><span>Running start (on the ground: begins already moving)</span></label>`));
    $('#launchOn').onchange = e => { app.launchOn = e.target.checked; };
    slider(tm, { label: 'Start speed', min: 0, max: 4, step: 0.05, value: g.launch.vx, fmt: v => `${v.toFixed(2)} m/s`, oninput: v => { g.launch.vx = v; } });
  }
  if (g.gate) {
    tm.appendChild(el(`<label class="sl" style="grid-template-columns:auto 1fr"><input type="checkbox" id="gateOn" ${app.gateOn ? 'checked' : ''}><span>Wait for touchdown (the clock pauses until the foot lands)</span></label>`));
    $('#gateOn').onchange = e => { app.gateOn = e.target.checked; ctx.gaitChanged(); };
  }
  tm.appendChild(el('<p class="lead">Running start and start speed apply at the next restart.</p>'));

  const ex = section(box, 'Save and share', 'JSON, Python dict');
  ex.appendChild(el('<div class="btns"><button id="exportGait">Download JSON</button><button id="copyPy">Copy as Python dict</button><label class="btnlike"><button type="button" id="impBtn">Open JSON…</button><input type="file" id="importGait" accept=".json" hidden></label></div>'));
  ex.appendChild(el('<p class="lead">Radians, ready for <span class="num">forrest-playground-run</span>. Hypothetical changes are listed separately.</p>'));
  $('#exportGait').onclick = () => exportGait(ctx);
  $('#copyPy').onclick = async () => { await navigator.clipboard.writeText(pyDict(ctx, effectiveGait(app.gait, app.shape, app))); ctx.toastText('Copied Python gait dict.'); };
  $('#impBtn').onclick = () => $('#importGait').click();
  $('#importGait').onchange = async e => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      const j = JSON.parse(await f.text());
      const raw = j && typeof j === 'object' ? (j.gait || j) : null;
      if (!raw || typeof raw.T !== 'number' || !Number.isFinite(raw.T) || !(raw.T > 0) || !Array.isArray(raw.hip) || raw.hip.length < 2 || !Array.isArray(raw.winch) || raw.winch.length < 2) {
        throw new Error('missing positive T, hip, or winch keyframes');
      }
      const cleanKeys = (pts, name) => pts.map(pt => {
        if (!Array.isArray(pt) || pt.length !== 2 || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
          throw new Error(`invalid keyframe point in ${name}`);
        }
        return [Number(pt[0]), Number(pt[1])];
      }).sort((a, b) => a[0] - b[0]);
      const normalized = { ...gaitDefaults(app.sim.conv), ...raw, hip: cleanKeys(raw.hip, 'hip'), winch: cleanKeys(raw.winch, 'winch') };
      if (!(Number.isFinite(normalized.T_start) && normalized.T_start > 0)) normalized.T_start = normalized.T;
      app.gait = normalized;
      app.gaitName = f.name.replace(/\.json$/, '');
      app.shape = defaultShape();
      app.launchOn = !!app.gait.launch;
      app.gateOn = !!app.gait.gate;
      buildGaitTab(ctx);
      ctx.resetSim();
      if (j.HYPOTHETICAL_overrides) ctx.toastText('Imported gait curves (file also had hypothetical tendon overrides, which were not applied).');
    } catch (err) {
      ctx.toastText(`Could not import gait JSON: ${err.message}`);
    } finally {
      e.target.value = '';
    }
  };
  ctx.updateEditors();
  ctx.syncGaitButtons();
}

function buildRecordingPanel(ctx, box) {
  const { app, A } = ctx;
  const list = A.recIndex || [];
  if (!list.length) {
    box.appendChild(el('<p class="lead">No recordings yet. Record a policy with <span class="num">forrest-playground-record</span>, or run an exported gait on WarpSim with <span class="num">forrest-playground-run</span>.</p>'));
    return;
  }
  app.recFile ||= list[0].file;
  const kinds = {};
  for (const r of list) (kinds[r.kind] ||= []).push(r);
  box.appendChild(el('<p class="lead">Motions recorded elsewhere: RL policies driving the free robot, or exported gaits run on WarpSim.</p>'));

  const sel = document.createElement('select');
  sel.id = 'recSel';
  sel.style.width = '100%';
  for (const [k, rs] of Object.entries(kinds)) {
    const og = document.createElement('optgroup');
    og.label = k;
    for (const r of rs) og.appendChild(makeOption(r.file, r.title, r.file === app.recFile));
    sel.appendChild(og);
  }
  box.appendChild(sel);

  const note = el('<p class="lead" style="margin-top:6px"></p>');
  box.appendChild(note);
  const recWarn = el('<div class="hyponote" hidden></div>');
  box.appendChild(recWarn);

  const simMotor = app.sim.plant.motor_model || 'hardware_v1';
  const showNote = () => {
    const r = list.find(x => x.file === app.recFile);
    note.textContent = r ? `${r.note} ${r.seconds.toFixed(1)} s long.` : '';
    const msgs = [];
    if (r?.model && r.model !== app.model) {
      msgs.push(`Robot-model mismatch: recorded on "${r.model}", while the playground is showing "${app.model}" (cable tensions and Replay will not match).`);
    }
    if (r?.motor_model && r.motor_model !== simMotor) {
      msgs.push(`Motor-model mismatch: recorded with "${r.motor_model}" motors, while the playground simulates "${simMotor}" (Watch is exact, Replay commands will differ).`);
    }
    recWarn.hidden = !msgs.length;
    recWarn.textContent = msgs.join(' ');
  };
  showNote();
  sel.onchange = e => { app.recFile = e.target.value; showNote(); showFrom(); if (app.runMode === 'watch') ctx.startWatch(); };

  const watching = app.runMode === 'watch';
  box.appendChild(el('<h3>Watch it</h3>'));
  box.appendChild(el('<p class="lead">Shows exactly what was recorded. Nothing is simulated here; cable tensions are worked out from the recorded pose.</p>'));
  const wb = el(`<button class="bigtoggle ${watching ? '' : 'primary'}"></button>`);
  wb.textContent = watching ? 'Stop watching' : 'Watch the recording';
  box.appendChild(wb);
  wb.onclick = () => (watching ? ctx.stopWatch() : ctx.startWatch());
  if (watching) {
    const row = el('<div class="sl" style="grid-template-columns:auto 1fr 74px"><label>Position</label><input type="range" id="watchScrub" min="0" max="1" step="0.001" value="0" aria-label="Position in the recording"><span class="v" id="watchScrubV"></span></div>');
    box.appendChild(row);
    row.querySelector('input').oninput = e => { app.watch.t = +e.target.value * app.watch.rec.duration; app.watch.dirty = true; };
  }
  if (import.meta.env.DEV && watching) {
    const cb = el('<button>Save 0.1× video</button>');
    box.appendChild(cb);
    cb.onclick = async () => { cb.disabled = true; try { const r = await captureWatch(ctx); ctx.toastText(`Saved ${r.frames} frames to captures/${r.id}/`); } catch (err) { ctx.toastText(`Capture failed: ${err.message}`); } finally { cb.disabled = false; } };
  }

  box.appendChild(el('<h3>Replay its motor commands here</h3>'));
  box.appendChild(el('<p class="lead">Starts from the recorded state and feeds the recorded motor targets into this setup\'s physics. Without the policy\'s feedback it drifts away from the recording; where and how it drifts is the interesting part.</p>'));

  const from = el(`<div class="sl" style="grid-template-columns:auto 1fr 74px"><label>Start at</label><input type="range" min="0" max="1" step="0.01" value="${app.repFrom ?? 0.3}" aria-label="Replay start"><span class="v"></span></div>`);
  box.appendChild(from);
  const fromIn = from.querySelector('input'), fromV = from.querySelector('.v');
  async function showFrom() {
    try { const rec = await ctx.getRecording(app.recFile); fromV.textContent = `${(+fromIn.value * rec.duration).toFixed(1)} s`; } catch { fromV.textContent = '—'; }
  }
  showFrom();
  fromIn.oninput = () => { app.repFrom = +fromIn.value; showFrom(); };

  const replaying = app.runMode === 'replay';
  const rb = el('<button class="bigtoggle"></button>');
  rb.textContent = replaying ? 'Stop replay' : 'Replay commands';
  box.appendChild(rb);
  rb.onclick = async () => {
    if (replaying) { ctx.stopGait(); buildGaitTab(ctx); return; }
    const rec = await ctx.getRecording(app.recFile);
    if (!rec.targets) { ctx.toastText('This recording has no motor targets.'); return; }
    const recMotor = rec.provenance?.motor_model;
    if (recMotor && recMotor !== simMotor) {
      ctx.toastText(`Note: replaying "${recMotor}" policy targets on "${simMotor}" motors.`);
    }
    const t0 = (app.repFrom ?? 0.3) * rec.duration;
    ctx.startReplay(() => new RecordingSource(app.sim, rec, { from: t0 }));
  };

  box.appendChild(el('<h3>Edit it</h3>'));
  box.appendChild(el('<p class="lead">Turns one recorded stride (left touchdown to the next) into a hand-made table you can play and change.</p>'));
  const mk = el('<button>Make a table from one stride</button>');
  box.appendChild(mk);
  mk.onclick = async () => {
    const rec = await ctx.getRecording(app.recFile);
    const g = strideToGait(rec, app.sim);
    if (!g) { ctx.toastText('Not enough complete strides with foot contact in this recording.'); return; }
    ctx.unfreeze();
    if (app.runMode === 'watch') ctx.stopWatch({ rebuildGait: false });
    if (app.runMode === 'gait' || app.runMode === 'replay') ctx.stopGait();
    app.gait = { ...gaitDefaults(app.sim.conv), ...g };
    app.gaitName = `stride of ${rec.provenance?.policy || 'recording'}`;
    app.shape = defaultShape();
    app.launchOn = true; app.gateOn = false;
    app.source = 'table';
    app.runner.setGait(effectiveGait(app.gait, app.shape, app), { restart: true });
    buildGaitTab(ctx);
    ctx.toastText(`Table made from a ${g.T.toFixed(2)} s stride. Start it on the ground to compare.`);
  };
}

export function exportPayload(ctx) {
  const { app } = ctx;
  return {
    format: 'forrest-playground-gait/1',
    note: 'gait keys in radians, phase 0..1, left leg (right leg +0.5)',
    gait: effectiveGait(app.gait, app.shape, app),
    playground: { model: app.model, setup: app.mode, started_from: app.gaitName, support: app.mode === 'hung' ? null : { fraction: app.sim.gantry.fade, height_above_floor_m: app.sim.gantry.z - app.sim.floorZ } },
    HYPOTHETICAL_overrides: app.sim.hypothetical ? app.sim.overrides : null,
    manual_motors_active: app.runner.manual.filter(m => m.on).map(m => ({ joint: m.name, target_rad: m.target, max_speed_rad_s: m.speed })),
  };
}

function exportGait(ctx) {
  const { app } = ctx;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(exportPayload(ctx), null, 1)], { type: 'application/json' }));
  a.download = `forrest_gait_${app.gaitName}_edit.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function toPy(v, { tuples = false } = {}) {
  if (v === null || v === undefined) return 'None';
  if (typeof v === 'boolean') return v ? 'True' : 'False';
  if (typeof v === 'number') return String(v);
  if (typeof v === 'string') return JSON.stringify(v).replace(/'/g, "\\'").replace(/^"|"$/g, "'");
  if (Array.isArray(v)) {
    const inner = v.map(x => toPy(x, { tuples })).join(', ');
    return tuples ? `(${inner}${v.length === 1 ? ',' : ''})` : `[${inner}]`;
  }
  return '{' + Object.entries(v).map(([k, val]) => `${toPy(k)}: ${toPy(val, { tuples })}`).join(', ') + '}';
}

export function pyDict(ctx, g) {
  const { app } = ctx;
  const keys = k => '[' + k.map(([p, v]) => `(${p.toFixed(3)}, ${v.toFixed(3)})`).join(', ') + ']';
  const parts = [`T_start=${g.T_start}`, `T=${g.T}`, `t_hold=${g.t_hold}`, `ramp_cycles=${g.ramp_cycles}`, `hip_kd_scale=${g.hip_kd_scale}`, `smooth=${g.smooth}`,
    `stand=${toPy(g.stand)}`, `hip=${keys(g.hip)}`, `winch=${keys(g.winch)}`];
  if (g.launch) parts.push(`launch=${toPy(g.launch)}`);
  if (g.gate) parts.push(`gate=${toPy(g.gate, { tuples: true })}`);
  const hyp = app.sim.hypothetical ? `  # HYPOTHETICAL tendon overrides were active: ${JSON.stringify(app.sim.overrides)}` : '';
  return `${toPy(`playground_${app.gaitName}`)}: dict(${parts.join(', ')}),${hyp}`;
}
