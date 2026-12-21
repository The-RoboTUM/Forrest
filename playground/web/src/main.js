// Forrest gait playground: wiring of MuJoCo WASM plant, gait runner, views and controls.
// Structure: Motors tab (drive the four motors directly) · Gait tab (play and edit a walking cycle) ·
// Lab tab (hypothetical changes, posing). Detail lives behind disclosures, the stage only shows what matters now.

import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/500.css';
import '@fontsource/ibm-plex-sans/600.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import './style.css';
import loadMujoco from '@mujoco/mujoco';
import { ForrestSim, J, NAMES, SIDES, TENDONS, CONV, configureRobot } from './core/forrest.js';
import { Runner } from './core/runner.js';
import { gaitDefaults } from './core/gait.js';
import { Recording, RecordingSource, applyRecordedState, strideToGait } from './core/recording.js';
import { EVENT_STYLE } from './core/events.js';
import { FrameGeom, TENDON_STYLE, PAL } from './view/geom.js';
import { Scene3D } from './view/scene3d.js';
import { Side2D } from './view/side2d.js';
import { Plots } from './view/plots.js';
import { CurveEditor } from './ui/curveEditor.js';
import { Timeline } from './ui/timeline.js';

const DEG = 57.29577951308232;
const $ = s => document.querySelector(s);
// Everything below comes from the generated bundle (../bundle, served at the site root). The website holds no
// robot facts of its own; see docs/ground-truth.md.
const ASSETS = './';

const MOTORS = [ // the four sagittal motors, in panel order
  { i: 2, side: 'l', kind: 'hip' }, { i: 3, side: 'l', kind: 'winch' },
  { i: 6, side: 'r', kind: 'hip' }, { i: 7, side: 'r', kind: 'winch' },
];
const MOTOR_TEXT = {
  hip: { name: 'Hip', desc: 'Swings the whole leg forward (+) and back (−).', range: [-60, 100] },
  winch: { name: 'Winch', desc: 'Winds the knee cable (KFT). Below about −20° it pulls and folds the leg; above it the cable is slack.', range: [-180, 40] },
  roll: { name: 'Hip roll', desc: '', range: [-30, 30] },
  lat: { name: 'Hip sideways', desc: '', range: [-30, 30] },
};

const defaultShape = () => ({ hipScale: 1, hipOffset: 0, winchDepth: 1, winchShift: 0 });
const ctrlSub = () => Math.max(1, Math.round(CONV.ctrl_dt / (app.sim?.dt || 0.002)));

const app = {
  model: 'proposed', mode: 'hung', gaitRunning: false, playing: true, speed: 1, slowmo: false, slowUntil: 0,
  autoPause: true, frozen: false, touched: false, gaitName: 'v5e', building: false, gaitStatusKey: null,
  shape: defaultShape(), snaps: 0, source: 'table', watch: null,
};
let A, buildSeq = 0;

// ---------------------------------------------------------------- assets + sim lifecycle
async function fetchJson(url) { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); }
async function loadAssets() {
  const [robot, gaits, vjson, vbin] = await Promise.all([fetchJson(ASSETS + 'robot.json'), fetchJson(ASSETS + 'gaits.json'),
    fetchJson(ASSETS + 'visual.json'), fetch(ASSETS + 'visual.bin').then(r => r.arrayBuffer())]);
  const hulls = [...new Set(Object.values(robot.models).flatMap(m => m.collision_meshes))];
  const meshes = Object.fromEntries(await Promise.all(hulls.map(async f => [f, new Uint8Array(await (await fetch(ASSETS + 'meshes/' + f)).arrayBuffer())])));
  return { robot, gaits: gaits.gaits, visual: { json: vjson, bin: vbin }, meshes, xml: {} };
}

async function buildSim() {
  const seq = ++buildSeq;
  app.building = true;
  if (app.watch) stopWatch({ reset: false });
  if (app.runner && !app.runner.isKeyframe) stopGait();
  $('#loading').hidden = false;
  try {
    await new Promise(r => setTimeout(r, 20));
    if (seq !== buildSeq) return;
    const key = `${app.model}_${app.mode}`;
    if (!A.xml[key]) {
      const resp = await fetch(ASSETS + `models/${key}.xml`);
      if (!resp.ok) throw new Error(`models/${key}.xml: ${resp.status}`);
      A.xml[key] = await resp.text();
    }
    if (seq !== buildSeq) return;
    const prev = app.sim;
    const prevTendons = TENDONS.join(',');
    configureRobot(A.robot, app.model);
    const nextSim = new ForrestSim(app.mj, { xml: A.xml[key], meshes: A.meshes, plant: A.robot.models[app.model], mode: app.mode, model: app.model });
    prev?.dispose();
    app.sim = nextSim;
    if (prev && prev.mode !== 'hung' && app.mode !== 'hung') Object.assign(app.sim.gantry, { fade: prev.gantry.fade, z: prev.gantry.z });
    if (prev) for (const [k, v] of Object.entries(prev.overrides)) if (k in app.sim.ten) app.sim.setOverride(k, v);
    app.runner = new Runner(app.sim, effectiveGait());
    app.geom = new FrameGeom(app.sim);
    app.scene.build(app.sim, app.geom, A.visual);
    if (TENDONS.join(',') !== prevTendons) {
      legend();
      if ($('#tab-lab').children.length) buildLabTab();
      const leg = app.plots.leg;
      app.plots.destroy();
      app.plots = new Plots($('#plots'), $('#plotTabs'), [{ title: 'Gait timeline', el: $('#timeline') }]);
      app.plots.setLeg(leg);
    }
    buildMotorsTab();
    buildSupport();
    app.building = false;
    resetSim();
    app.scene.render();
  } finally {
    if (seq === buildSeq) {
      app.building = false;
      $('#loading').hidden = true;
    }
  }
}

function resetSim({ keepSource = false } = {}) {
  const r = app.runner;
  if (app.watch && !keepSource) { app.watch.t = 0; app.watch.dirty = true; app.plots.clear(); r.events.reset(); $('#eventlog ol').innerHTML = ''; return; }
  r.gaitOn = app.gaitRunning;
  const replayingNow = app.gaitRunning && !r.isKeyframe; // Restart keeps a running replay
  if (!keepSource && !replayingNow) r.setGait(effectiveGait(), { restart: true });
  for (const mo of r.manual) mo.on = false;
  const replaying = !r.isKeyframe;
  r.reset({ launch: app.gaitRunning && (replaying || (app.mode !== 'hung' && !!app.gait.launch && app.launchOn !== false)) });
  app.viewT = app.sim.time;
  app.plots.clear();
  app.editors?.forEach(e => { e.trace = [[], []]; });
  $('#eventlog ol').innerHTML = '';
  app.snaps = 0;
  app.tlEvents = [];
  hideCollapse();
  setFrozen(false);
  refreshFrame(true);
}

// ---------------------------------------------------------------- gait definition + shaping
function setGaitFromPreset(name) {
  app.gaitName = name;
  app.gait = { ...gaitDefaults(), ...structuredClone(A.gaits[name]) };
  app.shape = defaultShape();
  app.launchOn = !!app.gait.launch;
  app.gateOn = !!app.gait.gate;
}

function effectiveGait() {
  const g = structuredClone(app.gait), s = app.shape;
  const mean = g.hip.reduce((a, k) => a + k[1], 0) / g.hip.length;
  g.hip = g.hip.map(([p, v]) => [p, mean + (v - mean) * s.hipScale + s.hipOffset / DEG]);
  const slack = Math.max(...g.winch.map(k => k[1]));
  g.winch = g.winch.map(([p, v]) => [((p + s.winchShift) % 1 + 1) % 1, v < slack ? slack + (v - slack) * s.winchDepth : v]).sort((a, b) => a[0] - b[0]);
  if (app.launchOn === false) delete g.launch;
  if (app.gateOn === false) delete g.gate;
  return g;
}
function unshapeHip(k) {
  const s = app.shape, mean = app.gait.hip.reduce((a, x) => a + x[1], 0) / app.gait.hip.length;
  return k.map(([p, v]) => [p, mean + (v - s.hipOffset / DEG - mean) / (s.hipScale || 1)]);
}
function unshapeWinch(k) {
  const s = app.shape, slack = Math.max(...app.gait.winch.map(x => x[1]));
  if (!s.winchDepth) return app.gait.winch.map(x => [...x]);
  return k.map(([p, v]) => [((p - s.winchShift) % 1 + 1) % 1, v < slack ? slack + (v - slack) / s.winchDepth : v]).sort((a, b) => a[0] - b[0]);
}
function gaitChanged() { branchHere(); app.runner.setGait(effectiveGait()); updateEditors(); }

function startGait() { app.gaitRunning = true; app.playing = true; resetSim(); syncGaitButtons(); }
function stopGait() {
  app.gaitRunning = false; app.runner.gaitOn = false;
  if (!app.runner.isKeyframe) {
    app.runner.setGait(effectiveGait(), { restart: true });
    // Clear RecordingSource snapshots so rewinding after stopping a replay never mixes source snapshot formats.
    app.runner.history.clear();
    app.runner._record();
    app.viewT = app.sim.time;
    app.plots.clear();
  }
  syncGaitButtons();
}

// ---------------------------------------------------------------- small UI builders
function el(html) { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; }
function slider(box, { label, min, max, step, value, fmt = v => v, oninput }) {
  const r = el(`<div class="sl"><label></label><input type="range" min="${min}" max="${max}" step="${step}" value="${value}"><span class="v"></span></div>`);
  r.querySelector('label').textContent = label;
  const inp = r.querySelector('input'), val = r.querySelector('.v');
  inp.setAttribute('aria-label', label);
  const show = () => { val.textContent = fmt(+inp.value); };
  inp.addEventListener('input', () => { show(); oninput(+inp.value); });
  show();
  box.appendChild(r);
  return { inp, set: v => { inp.value = v; show(); } };
}
function section(box, title, note = '', open = false) {
  const d = el(`<details class="sec"${open ? ' open' : ''}><summary>${title}${note ? ` <small>${note}</small>` : ''}</summary><div></div></details>`);
  box.appendChild(d);
  return d.querySelector('div');
}
function segmented(root, attr, onPick) {
  root.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
    root.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    onPick(b.dataset[attr], b);
  }));
}

// ---------------------------------------------------------------- Motors tab
function buildMotorsTab() {
  const box = $('#tab-motors');
  box.innerHTML = '';
  app.gaitStatusKey = null;
  box.appendChild(el(`<p class="lead">Four motors move the legs. Everything below the knee is moved only by cables and springs: drag a motor and watch which cables tighten.</p>`));
  box.appendChild(el(`<div class="status" id="gaitStatus"></div>`));
  app.motorUI = [];
  for (const s of SIDES) {
    box.appendChild(el(`<h3>${s === 'l' ? 'Left' : 'Right'} leg</h3>`));
    for (const m of MOTORS.filter(x => x.side === s)) app.motorUI.push(motorCard(box, m, true));
  }
  const more = section(box, 'Hip roll and sideways', 'held at 0, out of the side-view plane');
  for (const [i, kind] of [[0, 'roll'], [1, 'lat'], [4, 'roll'], [5, 'lat']]) app.motorUI.push(motorCard(more, { i, side: NAMES[i][0], kind }, false));
  syncGaitButtons();
}

function motorCard(box, m, full) {
  const t = MOTOR_TEXT[m.kind], mo = app.runner.manual[m.i];
  const card = el(`<div class="mcard">
      <div class="mtop"><span class="mname">${m.side === 'l' ? 'Left' : 'Right'} ${t.name.toLowerCase()}</span><span class="chip"></span></div>
      ${full ? `<p class="mdesc">${t.desc}</p>` : ''}
      <div class="srow"><input type="range" min="${t.range[0]}" max="${t.range[1]}" step="0.5" aria-label="${t.name} target"><span class="mval"></span></div>
      <div class="tq" title="Motor torque; the tick marks the datasheet limit at the current speed"><div class="tqbar"><i></i><b></b></div><span class="tqv num"></span></div>
      <div class="mfoot"><button class="back" hidden>Give back to the gait</button></div>
    </div>`);
  box.appendChild(card);
  const inp = card.querySelector('input');
  inp.addEventListener('input', () => {
    branchHere();
    mo.on = true; mo.target = +inp.value / DEG; app.touched = true;
    if (!app.playing && !app.frozen) { app.playing = true; updatePlay(); }
  });
  card.querySelector('.back').onclick = () => { mo.on = false; };
  mo.speed = 300 / DEG;
  if (full) {
    const more = el(`<details class="sub"><summary>Speed and timed moves</summary><div></div></details>`);
    card.appendChild(more);
    const b = more.querySelector('div');
    slider(b, { label: 'Max speed', min: 10, max: 2000, step: 10, value: 300, fmt: v => `${v.toFixed(0)} °/s`, oninput: v => { mo.speed = v / DEG; } });
    const f = el(`<div class="form">
        <span>Move to</span><span><input type="number" class="to" value="${m.kind === 'winch' ? -120 : 40}" step="5"> ° at <input type="number" class="sp" value="${m.kind === 'winch' ? 800 : 300}" step="50"> °/s</span>
        <span>Hold for</span><span><input type="number" class="du" value="0.25" step="0.05" min="0"> s, then <select class="rel"><option value="back">go back</option><option value="hold">stay</option></select></span>
        <span>Start</span><span><select class="when"><option value="now">now</option><option value="delay">after a delay</option><option value="phase">at gait phase</option></select> <input type="number" class="at" value="0.5" step="0.05" hidden></span>
        <span></span><span><button class="go primary">Run move</button> <span class="pend hint"></span></span>
      </div>`);
    b.appendChild(f);
    const when = f.querySelector('.when'), at = f.querySelector('.at');
    when.onchange = () => { at.hidden = when.value === 'now'; at.value = when.value === 'phase' ? 0.6 : 0.5; };
    f.querySelector('.go').onclick = () => {
      branchHere();
      const r = app.runner, sim = app.sim;
      let start = sim.time;
      if (when.value === 'delay') start += Math.max(0, +at.value);
      if (when.value === 'phase') {
        if (!app.gaitRunning) { toastText('Start the gait first to time a move by gait phase.'); return; }
        const leg = m.side === 'l' ? 0 : 1;
        start += ((((+at.value - r.gait.legPhase(leg)) % 1) + 1) % 1) * r.gait.G.T;
      }
      r.addAction({ motor: m.i, target: +f.querySelector('.to').value / DEG, speed: Math.max(1, +f.querySelector('.sp').value) / DEG, start, duration: Math.max(0, +f.querySelector('.du').value), release: f.querySelector('.rel').value });
      app.touched = true;
      if (!app.playing) { app.playing = true; updatePlay(); }
    };
  }
  return { m, card, inp, val: card.querySelector('.mval'), chip: card.querySelector('.chip'), tq: card.querySelector('.tq'), back: card.querySelector('.back'), pend: card.querySelector('.pend') };
}

function updateMotorUI() {
  const sim = app.sim, r = app.runner;
  for (const u of app.motorUI || []) {
    const n = NAMES[u.m.i], mo = r.manual[u.m.i];
    const tq = sim.jointTorque(n);
    const peak = sim.jointPeak(n);
    const lim = sim.jointLimit(n);
    const sat = sim.jointSaturated(n);
    const actual = sim.q(n) * DEG, cmd = r.commanded[u.m.i] * DEG;
    if (document.activeElement !== u.inp) u.inp.value = mo.on ? mo.target * DEG : cmd;
    const tgt = mo.on ? mo.target * DEG : cmd;
    u.val.textContent = Math.abs(tgt - actual) > 3 ? `${actual.toFixed(0)}° → ${tgt.toFixed(0)}°` : `${actual.toFixed(0)}°`;
    const replay = app.gaitRunning && !r.isKeyframe;
    const state = app.watch ? 'rec' : mo.on ? 'manual' : replay ? 'replay' : app.gaitRunning ? 'gait' : 'hold';
    u.chip.textContent = { manual: 'you control it', gait: 'follows the gait', hold: 'holding', rec: 'recorded', replay: 'replays the recording' }[state];
    u.inp.disabled = !!app.watch;
    u.chip.classList.toggle('manual', state === 'manual');
    u.card.classList.toggle('manual', state === 'manual');
    u.back.hidden = !(mo.on && app.gaitRunning);
    u.tq.classList.toggle('sat', sat);
    u.tq.querySelector('i').style.width = `${Math.min(100, 100 * Math.abs(tq) / peak)}%`;
    u.tq.querySelector('b').style.left = `${Math.min(100, 100 * lim / peak)}%`;
    u.tq.querySelector('.tqv').textContent = sat ? `${Math.abs(tq).toFixed(0)} N·m, at limit` : `${Math.abs(tq).toFixed(0)} N·m`;
    if (u.pend) {
      const p = r.actions.filter(a => a.motor === u.m.i);
      u.pend.textContent = p.length ? (p[0].state === 'wait' ? `starts in ${(p[0].start - sim.time).toFixed(2)} s` : 'running…') : '';
    }
  }
  const st = $('#gaitStatus');
  if (st) {
    const anyManual = r.manual.some(x => x.on);
    const key = `${app.gaitRunning ? 1 : 0}:${anyManual ? 1 : 0}`;
    if (app.gaitStatusKey !== key) {
      app.gaitStatusKey = key;
      st.className = 'status' + (app.gaitRunning ? ' on' : '');
      st.innerHTML = app.gaitRunning
        ? `<span>The gait drives the motors. Drag any slider to take that motor over.</span>${anyManual ? '<button id="allBack">All back</button>' : ''}`
        : `<span>No gait running: motors hold where you put them.</span><button id="goGait">Start gait</button>`;
      $('#allBack')?.addEventListener('click', () => r.manual.forEach(x => { x.on = false; }));
      $('#goGait')?.addEventListener('click', () => { selectTab('gait'); });
    }
  }
}

// ---------------------------------------------------------------- Gait tab
function buildGaitTab() {
  app.editors?.forEach(e => e.destroy());
  app.editors = [];
  const box = $('#tab-gait');
  box.innerHTML = '';
  const groups = {};
  for (const name of Object.keys(A.gaits)) (groups[name.replace(/[a-z]$/, '')] ||= []).push(name);
  const src = el('<div class="seg wide" role="radiogroup" aria-label="Motion source"><button data-src="table">Hand-made table</button><button data-src="recording">Recorded run</button></div>');
  box.appendChild(src);
  src.querySelectorAll('button').forEach(b => {
    b.setAttribute('aria-pressed', String(b.dataset.src === app.source));
    b.onclick = () => { if (app.source === b.dataset.src) return; if (app.watch) stopWatch(); if (app.gaitRunning) stopGait(); app.source = b.dataset.src; buildGaitTab(); };
  });
  if (app.source === 'recording') { buildRecordingPanel(box); return; }
  box.appendChild(el('<p class="lead">A gait is a loop: for each point of the stride (phase 0 → 1) the hip and the winch get a target. The right leg plays the same loop half a stride later.</p>'));
  box.appendChild(el('<button class="bigtoggle primary" id="gaitBtn"></button>'));
  const pre = el(`<div class="sl" style="grid-template-columns:auto minmax(0,1fr) auto"><label for="preset">Start from</label><select id="preset" style="width:100%">${Object.entries(groups).map(([g, ns]) =>
    `<optgroup label="${g}">${ns.map(n => `<option ${n === app.gaitName ? 'selected' : ''}>${n}</option>`).join('')}</optgroup>`).join('')}</select><button id="loadPreset">Load</button></div>`);
  box.appendChild(pre);
  box.appendChild(el(`<p class="lead" style="margin-top:-2px">Keyframe gait tables (from <span class="num">playground/adapter/gaits/</span> and <span class="num">motion_priors/gaits/</span>). Loading restarts the run.</p>`));
  $('#gaitBtn').onclick = () => (app.gaitRunning ? stopGait() : startGait());
  $('#loadPreset').onclick = () => { setGaitFromPreset($('#preset').value); buildGaitTab(); resetSim(); };
  slider(box, { label: 'Stride time', min: 0.4, max: 1.6, step: 0.01, value: app.gait.T, fmt: v => `${v.toFixed(2)} s`, oninput: v => { app.gait.T = v; gaitChanged(); } });
  const ed = el('<div id="editors"></div>');
  box.appendChild(ed);
  app.editors = [
    new CurveEditor(ed, { title: 'Hip', range: [-60, 100], hint: '+ = leg forward', onChange: k => { app.gait.hip = unshapeHip(k); gaitChanged(); } }),
    new CurveEditor(ed, { title: 'Winch', range: [-200, 40], hint: 'down = cable pulls, leg folds', onChange: k => { app.gait.winch = unshapeWinch(k); gaitChanged(); } }),
  ];
  box.appendChild(el('<p class="lead">Drag a point to change it, double-click to add one, right-click to remove one. <button class="link" id="openTimeline">Open as a timeline</button> to see each move as a block with its speed.</p>'));
  $('#openTimeline').onclick = () => openDrawer('timeline');

  const sh = section(box, 'Quick shaping', 'scale the curves');
  const shs = (label, k, rng, fmt) => slider(sh, { label, ...rng, value: app.shape[k], fmt, oninput: v => { app.shape[k] = v; gaitChanged(); } });
  shs('Hip swing size', 'hipScale', { min: 0.3, max: 1.8, step: 0.01 }, v => `${v.toFixed(2)}×`);
  shs('Hip lean', 'hipOffset', { min: -30, max: 30, step: 0.5 }, v => `${v.toFixed(1)}°`);
  shs('Winch fold depth', 'winchDepth', { min: 0, max: 1.6, step: 0.01 }, v => `${v.toFixed(2)}×`);
  shs('Winch timing', 'winchShift', { min: -0.2, max: 0.2, step: 0.005 }, v => `${v >= 0 ? '+' : ''}${v.toFixed(3)}`);
  const bake = el('<div class="btns"><button>Write into the curves</button></div>');
  bake.querySelector('button').onclick = () => { const g = effectiveGait(); app.gait.hip = g.hip; app.gait.winch = g.winch; app.shape = defaultShape(); buildGaitTab(); gaitChanged(); };
  sh.appendChild(bake);

  const tm = section(box, 'Start-up and timing', 'ramp, running start, damping');
  const g = app.gait;
  slider(tm, { label: 'First stride time', min: 0.4, max: 2, step: 0.01, value: g.T_start, fmt: v => `${v.toFixed(2)} s`, oninput: v => { g.T_start = v; gaitChanged(); } });
  slider(tm, { label: 'Ramp-up', min: 0, max: 8, step: 0.5, value: g.ramp_cycles, fmt: v => `${v} strides`, oninput: v => { g.ramp_cycles = v; gaitChanged(); } });
  slider(tm, { label: 'Hip damping', min: 0.5, max: 8, step: 0.1, value: g.hip_kd_scale, fmt: v => `${v.toFixed(1)}×`, oninput: v => { g.hip_kd_scale = v; gaitChanged(); } });
  slider(tm, { label: 'Curve smoothing', min: 0, max: 0.08, step: 0.001, value: g.smooth, fmt: v => v.toFixed(3), oninput: v => { g.smooth = v; gaitChanged(); } });
  if (g.launch) {
    tm.appendChild(el(`<label class="sl" style="grid-template-columns:auto 1fr"><input type="checkbox" id="launchOn" ${app.launchOn ? 'checked' : ''}><span>Running start (on the ground: begins already moving)</span></label>`));
    $('#launchOn').onchange = e => { app.launchOn = e.target.checked; };
    slider(tm, { label: 'Start speed', min: 0, max: 4, step: 0.05, value: g.launch.vx, fmt: v => `${v.toFixed(2)} m/s`, oninput: v => { g.launch.vx = v; } });
  }
  if (g.gate) {
    tm.appendChild(el(`<label class="sl" style="grid-template-columns:auto 1fr"><input type="checkbox" id="gateOn" ${app.gateOn ? 'checked' : ''}><span>Wait for touchdown (the clock pauses until the foot lands)</span></label>`));
    $('#gateOn').onchange = e => { app.gateOn = e.target.checked; gaitChanged(); };
  }
  tm.appendChild(el('<p class="lead">Running start and start speed apply at the next restart.</p>'));

  const ex = section(box, 'Save and share', 'JSON, Python dict');
  const eb = el(`<div class="btns"><button id="exportGait">Download JSON</button><button id="copyPy">Copy as Python dict</button><label class="btnlike"><button type="button" id="impBtn">Open JSON…</button><input type="file" id="importGait" accept=".json" hidden></label></div>`);
  ex.appendChild(eb);
  ex.appendChild(el('<p class="lead">Radians, ready for <span class="num">playground/adapter/run_on_warpsim.py</span> and <span class="num">motion_priors/</span>. Hypothetical changes are listed separately.</p>'));
  $('#exportGait').onclick = exportGait;
  $('#copyPy').onclick = async () => { await navigator.clipboard.writeText(pyDict(effectiveGait())); toastText('Copied the Python gait dict.'); };
  $('#impBtn').onclick = () => $('#importGait').click();
  $('#importGait').onchange = async e => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      const j = JSON.parse(await f.text());
      const raw = j && typeof j === 'object' ? (j.gait || j) : null;
      if (!raw || typeof raw.T !== 'number' || !(raw.T > 0) || !Array.isArray(raw.hip) || raw.hip.length < 2 || !Array.isArray(raw.winch) || raw.winch.length < 2) {
        throw new Error('missing positive T, hip, or winch keyframes');
      }
      app.gait = { ...gaitDefaults(), ...raw };
      app.gaitName = f.name.replace(/\.json$/, '');
      app.shape = defaultShape();
      app.launchOn = !!app.gait.launch;
      app.gateOn = !!app.gait.gate;
      buildGaitTab();
      resetSim();
      if (j.HYPOTHETICAL_overrides) toastText('Imported gait curves (file also had hypothetical tendon overrides, which were not applied).');
    } catch (err) {
      toastText(`Could not import gait JSON: ${err.message}`);
    } finally {
      e.target.value = '';
    }
  };
  updateEditors();
  syncGaitButtons();
}

// ---------------------------------------------------------------- recorded runs
async function loadRecordingIndex() {
  try { A.recIndex = (await fetchJson(ASSETS + 'recordings/index.json')).recordings; } catch { A.recIndex = []; }
}
async function getRecording(file) {
  A.recCache ||= {};
  return (A.recCache[file] ||= new Recording(await fetchJson(ASSETS + 'recordings/' + file)));
}

function buildRecordingPanel(box) {
  const list = A.recIndex || [];
  if (!list.length) {
    box.appendChild(el('<p class="lead">No recordings yet. Record a policy with <span class="num">playground/adapter/recordings.py</span>, or run an exported gait on WarpSim with <span class="num">playground/adapter/run_on_warpsim.py</span> (see README).</p>'));
    return;
  }
  app.recFile ||= list.find(r => r.file.startsWith('robust_v1_v4'))?.file || list[0].file;
  const kinds = {};
  for (const r of list) (kinds[r.kind] ||= []).push(r);
  box.appendChild(el('<p class="lead">Motions recorded elsewhere: RL policies from the monorepo driving the free robot, or exported gaits run on WarpSim.</p>'));
  const sel = el(`<select id="recSel" style="width:100%">${Object.entries(kinds).map(([k, rs]) => `<optgroup label="${k}">${rs.map(r => `<option value="${r.file}" ${r.file === app.recFile ? 'selected' : ''}>${r.title}</option>`).join('')}</optgroup>`).join('')}</select>`);
  box.appendChild(sel);
  const note = el('<p class="lead" style="margin-top:6px"></p>');
  box.appendChild(note);
  const showNote = () => { const r = list.find(x => x.file === app.recFile); note.textContent = r ? `${r.note} ${r.seconds.toFixed(1)} s long.` : ''; };
  showNote();
  sel.onchange = e => { app.recFile = e.target.value; showNote(); if (app.watch) startWatch(); };

  box.appendChild(el('<h3>Watch it</h3>'));
  box.appendChild(el('<p class="lead">Shows exactly what was recorded. Nothing is simulated here; cable tensions are worked out from the recorded pose.</p>'));
  const wb = el(`<button class="bigtoggle ${app.watch ? '' : 'primary'}">${app.watch ? 'Stop watching' : 'Watch the recording'}</button>`);
  box.appendChild(wb);
  wb.onclick = () => (app.watch ? stopWatch() : startWatch());
  if (app.watch) {
    const row = el('<div class="sl" style="grid-template-columns:auto 1fr 74px"><label>Position</label><input type="range" id="watchScrub" min="0" max="1" step="0.001" value="0" aria-label="Position in the recording"><span class="v" id="watchScrubV"></span></div>');
    box.appendChild(row);
    row.querySelector('input').oninput = e => { app.watch.t = +e.target.value * app.watch.rec.duration; app.watch.dirty = true; };
  }
  if (import.meta.env.DEV && app.watch) {
    // dev server only: frames go to captures/ through the vite plugin, tools/capture_to_mp4.py joins them
    const cb = el('<button>Save 0.1× video</button>');
    box.appendChild(cb);
    cb.onclick = async () => { cb.disabled = true; try { const r = await captureWatch(); toastText(`Saved ${r.frames} frames to captures/${r.id}/`); } catch (err) { toastText(`Capture failed: ${err.message}`); } finally { cb.disabled = false; } };
  }

  box.appendChild(el('<h3>Replay its motor commands here</h3>'));
  box.appendChild(el('<p class="lead">Starts from the recorded state and feeds the recorded motor targets into this setup\'s physics. Without the policy\'s feedback it drifts away from the recording; where and how it drifts is the interesting part.</p>'));
  const from = el(`<div class="sl" style="grid-template-columns:auto 1fr 74px"><label>Start at</label><input type="range" min="0" max="1" step="0.01" value="${app.repFrom ?? 0.3}" aria-label="Replay start"><span class="v"></span></div>`);
  box.appendChild(from);
  const fromIn = from.querySelector('input'), fromV = from.querySelector('.v');
  const showFrom = async () => { const rec = await getRecording(app.recFile); fromV.textContent = `${(+fromIn.value * rec.duration).toFixed(1)} s`; };
  showFrom();
  fromIn.oninput = () => { app.repFrom = +fromIn.value; showFrom(); };
  const replaying = app.gaitRunning && !app.runner.isKeyframe;
  const rb = el(`<button class="bigtoggle">${replaying ? 'Stop replay' : 'Replay commands'}</button>`);
  box.appendChild(rb);
  rb.onclick = async () => {
    if (replaying) { stopGait(); buildGaitTab(); return; }
    if (app.watch) stopWatch();
    const rec = await getRecording(app.recFile);
    if (!rec.targets) { toastText('This recording has no motor targets.'); return; }
    const t0 = (app.repFrom ?? 0.3) * rec.duration;
    app.runner.setSource(() => new RecordingSource(app.sim, rec, { from: t0 }));
    app.gaitRunning = true; app.playing = true; updatePlay();
    resetSim({ keepSource: true });
    buildGaitTab();
  };

  box.appendChild(el('<h3>Edit it</h3>'));
  box.appendChild(el('<p class="lead">Turns one recorded stride (left touchdown to the next) into a hand-made table you can play and change.</p>'));
  const mk = el('<button>Make a table from one stride</button>');
  box.appendChild(mk);
  mk.onclick = async () => {
    const rec = await getRecording(app.recFile);
    const g = strideToGait(rec);
    if (!g) { toastText('Not enough complete strides with foot contact in this recording.'); return; }
    if (app.watch) stopWatch();
    if (app.gaitRunning) stopGait();
    app.gait = { ...gaitDefaults(), ...g };
    app.gaitName = `stride of ${rec.provenance?.policy || 'recording'}`;
    app.shape = defaultShape();
    app.launchOn = true; app.gateOn = false;
    app.source = 'table';
    app.runner.setGait(effectiveGait(), { restart: true });
    buildGaitTab();
    toastText(`Table made from a ${g.T.toFixed(2)} s stride. Start it on the ground to compare.`);
  };
}

async function startWatch() {
  const rec = await getRecording(app.recFile);
  if (app.gaitRunning) stopGait();
  if (app.mode === 'hung') {
    app.mode = 'pitch';
    document.querySelectorAll('#setup button').forEach(x => x.setAttribute('aria-checked', String(x.dataset.mode === 'pitch')));
    await buildSim();
    toastText('Switched to "Ground, torso can tip" to show the recorded body motion.');
  }
  app.watch = { rec, t: 0, dirty: true, lastSample: -1, gantryOn: app.sim.gantry.on };
  app.sim.gantry.on = false; // nothing is simulated while watching, so no support either
  $('#support').hidden = true;
  app.runner.events.reset();
  app.plots.clear();
  $('#eventlog ol').innerHTML = '';
  app.playing = true; updatePlay();
  if (app.source === 'recording') buildGaitTab();
}

function stopWatch({ reset = true } = {}) {
  if (app.watch && app.sim) app.sim.gantry.on = app.watch.gantryOn;
  app.watch = null;
  if (app.sim) app.sim.rigHelpers = null;
  $('#support').hidden = app.mode === 'hung';
  if (reset) resetSim();
  if (app.source === 'recording') buildGaitTab();
}

function watchFrame(wall) {
  const w = app.watch, sim = app.sim;
  if (app.playing) { w.t += wall * app.speed; w.dirty = true; }
  if (w.t >= w.rec.duration) { w.t = w.rec.duration; if (app.playing) { app.playing = false; updatePlay(); } }
  if (!w.dirty) return;
  w.dirty = false;
  applyRecordedState(sim, w.rec, w.t);
  sim.d.time = w.t;
  const hp = w.rec.helpers;
  sim.rigHelpers = hp ? [w.rec.lerp(hp.speed_force_N, w.t), w.rec.lerp(hp.pitch_torque_Nm, w.t), hp.body_weight_N] : null;
  app.runner.events.update();
  const ev = app.runner.events.take();
  if (ev.length) onEvents(ev);
  if (w.t - w.lastSample >= 0.01 || w.t < w.lastSample) { app.plots.sample(sim); w.lastSample = w.t; }
  const sc = $('#watchScrub');
  if (sc && document.activeElement !== sc) { sc.value = w.rec.duration > 0 ? w.t / w.rec.duration : 0; $('#watchScrubV').textContent = `${w.t.toFixed(2)} s`; }
}

function updateEditors() {
  if (!app.editors?.length) return;
  const g = effectiveGait();
  app.editors[0].set(g.hip, g.smooth ?? 0.025);
  app.editors[1].set(g.winch, g.smooth ?? 0.025);
}

function syncGaitButtons() {
  const b = $('#gaitBtn');
  if (b) { b.textContent = app.gaitRunning ? 'Stop gait (motors hold)' : `Start gait “${app.gaitName}”`; b.classList.toggle('primary', !app.gaitRunning); }
}

// ---------------------------------------------------------------- Lab tab
function buildLabTab() {
  const box = $('#tab-lab');
  box.innerHTML = '';
  box.appendChild(el(`<p class="lead">Experiments that are not the real hardware. Anything changed here turns on the magenta “hypothetical” badge, and exports record it separately.</p>`));
  const w = section(box, 'Change a tendon', 'rest length, stiffness, extra pull', true);
  w.appendChild(el(`<div class="sl" style="grid-template-columns:110px 1fr"><label for="ovSide">Apply to</label><select id="ovSide"><option value="lr">both legs</option><option value="l">left leg</option><option value="r">right leg</option></select></div>`));
  w.appendChild(el(`<div class="ovr"><span class="h">Tendon</span><span class="h">Length (mm)</span><span class="h">Stiffness</span><span class="h">Pull (N)</span>
    ${TENDONS.map(t => `<span class="tn"><b>${TENDON_STYLE[t].name}</b><small>${TENDON_STYLE[t].full}</small></span><input type="number" step="1" value="0" data-t="${t}" data-f="restDelta" aria-label="${TENDON_STYLE[t].name} length change"><input type="number" step="0.1" value="1" data-t="${t}" data-f="kScale" aria-label="${TENDON_STYLE[t].name} stiffness factor"><input type="number" step="50" value="0" min="0" data-t="${t}" data-f="pull" aria-label="${TENDON_STYLE[t].name} extra pull">`).join('')}</div>`));
  w.appendChild(el(`<p class="lead" style="margin-top:6px">Length + makes the tendon longer (more slack). Stiffness is a factor. Pull adds tension along the cable as if a virtual motor pulled it.</p>`));
  w.appendChild(el('<div class="btns"><button id="ovReset">Undo all tendon changes</button></div>'));
  w.querySelectorAll('.ovr input').forEach(i => i.addEventListener('change', applyOverridesFromUI));
  $('#ovSide').onchange = applyOverridesFromUI;
  $('#ovReset').onclick = () => { w.querySelectorAll('.ovr input').forEach(i => { i.value = i.dataset.f === 'kScale' ? 1 : 0; }); applyOverridesFromUI(); };

  const p = section(box, 'Freeze and pose', 'set any joint by hand');
  p.appendChild(el(`<p class="lead">Stops the physics so you can set any joint, including the ones only cables move, and read the cable tension at that pose. Poses can be physically impossible (the knee linkage is not enforced); pressing Play lets physics take over again.</p>`));
  p.appendChild(el(`<div class="btns"><button id="freezeBtn">Freeze and pose</button><select id="poseLeg"><option value="l">left leg</option><option value="r">right leg</option></select></div><div id="poseSliders"></div>`));
  $('#freezeBtn').onclick = () => setFrozen(!app.frozen);
  $('#poseLeg').onchange = buildPose;

  const c = section(box, 'When the robot falls');
  c.appendChild(el(`<label class="sl" style="grid-template-columns:auto 1fr"><input type="checkbox" id="autopause" checked><span>Pause, so you can step back 1 s</span></label>`));
  $('#autopause').onchange = e => { app.autoPause = e.target.checked; };
}

function setFrozen(on) {
  if (on) branchHere(); // pose the moment that is on screen
  const was = app.frozen;
  app.frozen = on;
  const b = $('#freezeBtn');
  if (b) b.textContent = on ? 'Unfreeze' : 'Freeze and pose';
  if (on) { app.playing = false; updatePlay(); } else if (was && app.sim) app.sim.d.qvel.fill(0); // a posed state starts at rest
  buildPose();
}

function buildPose() {
  const box = $('#poseSliders');
  if (!box) return;
  box.innerHTML = '';
  if (!app.frozen) return;
  const s = $('#poseLeg').value;
  for (const [k, label, lo, hi] of [['hip', 'Hip', -60, 100], ['winch', 'Winch', -180, 40], ['knee', 'Knee', -90, 20], ['ankle', 'Ankle', -16, 92], ['mtp', 'Toe base (j5)', -20, 20], ['toe', 'Toe (j6)', -45, 150]]) {
    slider(box, { label, min: lo, max: hi, step: 0.5, value: app.sim.q(J[k](s)) * DEG, fmt: v => `${v.toFixed(1)}°`, oninput: v => {
      app.sim.setJoint(J[k](s), v / DEG);
      app.sim.d.qvel.fill(0);
      app.sim.mj.mj_forward(app.sim.m, app.sim.d);
      app.sim.switchTendons(); app.sim.measure();
      refreshFrame(true);
    } });
  }
}

function applyOverridesFromUI() {
  branchHere();
  const sides = $('#ovSide').value.split('');
  const vals = {};
  document.querySelectorAll('.ovr input').forEach(i => { (vals[i.dataset.t] ||= {})[i.dataset.f] = +i.value; });
  for (const s of SIDES) for (const t of TENDONS) {
    const v = vals[t];
    app.sim.setOverride(`${s}_${t}`, sides.includes(s) ? { restDelta: v.restDelta / 1000, kScale: v.kScale, pull: v.pull } : null);
  }
}

// ---------------------------------------------------------------- support card (ground setups)
function buildSupport() {
  const c = $('#support');
  c.hidden = app.mode === 'hung';
  if (c.hidden) return;
  const g = app.sim.gantry;
  c.innerHTML = `<div class="t">Support from above <span id="supPct"></span></div><div class="s" id="supTxt"></div>
    <input type="range" min="0" max="100" step="1" value="${Math.round(g.fade * 100)}" id="supSl" aria-label="Support">
    <details class="sub"><summary>Hold height</summary><div class="sl" style="grid-template-columns:1fr 70px"><input type="range" min="0.85" max="1.45" step="0.005" value="${(g.z - app.sim.floorZ).toFixed(3)}" id="supZ" aria-label="Hold height"><span class="v" id="supZv"></span></div></details>`;
  $('#supSl').oninput = e => { branchHere(); g.fade = +e.target.value / 100; app.touched = true; };
  $('#supZ').oninput = e => { g.z = app.sim.floorZ + +e.target.value; $('#supZv').textContent = `${(+e.target.value).toFixed(2)} m`; };
  $('#supZv').textContent = `${(g.z - app.sim.floorZ).toFixed(2)} m`;
}
function updateSupport() {
  if (app.mode === 'hung' || !$('#supPct')) return;
  const g = app.sim.gantry;
  $('#supPct').textContent = `${Math.round(g.fade * 100)} %`;
  $('#supTxt').textContent = g.fade > 0 ? `Carries ${g.force.toFixed(0)} N of the robot's ${app.sim.weight.toFixed(0)} N; the legs carry the rest.` : 'Off: the legs carry the whole robot.';
}

// ---------------------------------------------------------------- export
function exportPayload() {
  return {
    format: 'forrest-playground-gait/1',
    note: 'gait uses the gaits.py keys (radians, phase 0..1, left leg; right leg +0.5)',
    gait: effectiveGait(),
    playground: { model: app.model, setup: app.mode, started_from: app.gaitName, support: app.mode === 'hung' ? null : { fraction: app.sim.gantry.fade, height_above_floor_m: app.sim.gantry.z - app.sim.floorZ } },
    HYPOTHETICAL_overrides: app.sim.hypothetical ? app.sim.overrides : null,
    manual_motors_active: app.runner.manual.filter(m => m.on).map(m => ({ joint: m.name, target_rad: m.target, max_speed_rad_s: m.speed })),
  };
}
function exportGait() {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(exportPayload(), null, 1)], { type: 'application/json' }));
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
function pyDict(g) {
  const keys = k => '[' + k.map(([p, v]) => `(${p.toFixed(3)}, ${v.toFixed(3)})`).join(', ') + ']';
  const parts = [`T_start=${g.T_start}`, `T=${g.T}`, `t_hold=${g.t_hold}`, `ramp_cycles=${g.ramp_cycles}`, `hip_kd_scale=${g.hip_kd_scale}`, `smooth=${g.smooth}`,
    `stand=${toPy(g.stand)}`, `hip=${keys(g.hip)}`, `winch=${keys(g.winch)}`];
  if (g.launch) parts.push(`launch=${toPy(g.launch)}`);
  if (g.gate) parts.push(`gate=${toPy(g.gate, { tuples: true })}`);
  const hyp = app.sim.hypothetical ? `  # HYPOTHETICAL tendon overrides were active: ${JSON.stringify(app.sim.overrides)}` : '';
  return `"playground_${app.gaitName}": dict(${parts.join(', ')}),${hyp}`;
}

// ---------------------------------------------------------------- stepping
function stepN(n) {
  const r = app.runner, sub = ctrlSub();
  for (let i = 0; i < n; i++) {
    r.step();
    app.plots.sample(app.sim);
    if (r.k % sub === 0) {
      if (app.gaitRunning && app.editors?.length) for (let leg = 0; leg < 2; leg++) {
        const s = SIDES[leg], ph = r.gait.legPhase(leg), loaded = app.sim.footF[leg][2] > 10;
        app.editors[0].pushTrace(leg, ph, app.sim.q(J.hip(s)), loaded);
        app.editors[1].pushTrace(leg, ph, app.sim.q(J.winch(s)), loaded);
      }
    }
    const ev = r.events.take();
    if (ev.length) onEvents(ev);
    const why = app.sim.collapsed();
    if (why && app.autoPause && !app.collapseShown) { app.viewT = app.sim.time; showCollapse(why); return false; }
  }
  return true;
}

function renderEventItem(ol, e) {
  const st = EVENT_STYLE[e.type];
  const li = document.createElement('li');
  li.style.borderLeftColor = st.color;
  if (!st.headline) li.className = 'minor';
  li.innerHTML = `<span class="num">${e.t.toFixed(3)} s</span>`;
  li.append(e.text.trim());
  ol.prepend(li);
  if (ol.children.length > 250) ol.lastChild.remove();
}

function onEvents(evs) {
  app.plots.addEvents(evs);
  const ol = $('#eventlog ol');
  for (const e of evs) {
    const st = EVENT_STYLE[e.type];
    renderEventItem(ol, e);
    if (st.headline || ['touchdown', 'saturation', 'gst_release'].includes(e.type)) app.scene.flash(e, st);
    if (app.gaitRunning && app.runner.isKeyframe && (st.headline || e.type === 'touchdown')) {
      app.tlEvents.push({ ph: app.runner.gait.legPhase(0), color: st.color, t: e.t });
      if (app.tlEvents.length > 30) app.tlEvents.shift();
    }
    if (st.headline) {
      app.snaps++;
      toast(e, st);
      if (app.slowmo) app.slowUntil = performance.now() + 700;
    }
  }
}

function openDrawer(tab) {
  const d = $('#drawer');
  d.hidden = false;
  $('#drawerBtn').setAttribute('aria-expanded', 'true');
  app.plots.show(tab === 'timeline' ? app.plots.defs.length : 0);
  requestAnimationFrame(() => { app.plots.resize(); app.plots.redraw(); });
}

function toast(e, st) {
  const t = el(`<div class="toast" style="border-left-color:${st.color}"><span class="num">${e.t.toFixed(2)} s</span></div>`);
  t.append(e.text.trim());
  $('#toasts').prepend(t);
  setTimeout(() => t.remove(), 2600);
  while ($('#toasts').children.length > 4) $('#toasts').lastChild.remove();
}
function toastText(text) { toast({ t: app.sim.time, text }, { color: PAL.drive }); }

function humanWhy(why) {
  if (why.startsWith('non-foot contact')) return `a part other than the feet hit the ground (${why.split(': ')[1]})`;
  if (why.startsWith('base height')) return `the body sank below ${CONV.fall.min_base_height_m} m`;
  if (why.startsWith('torso pitch')) return 'the torso tipped over';
  return why;
}
function showCollapse(why) {
  app.playing = false; updatePlay(); app.collapseShown = true;
  const c = $('#collapse');
  c.hidden = false;
  c.innerHTML = `<span>The robot fell at ${app.sim.time.toFixed(2)} s: ${humanWhy(why)}.</span><button id="cRew">Back 1 s</button><button id="cReset">Restart</button><button id="cGo">Keep going</button>`;
  $('#cRew').onclick = () => rewind(1.0);
  $('#cReset').onclick = () => resetSim();
  $('#cGo').onclick = () => { $('#collapse').hidden = true; app.playing = true; updatePlay(); };
}
function hideCollapse() { $('#collapse').hidden = true; app.collapseShown = false; }

// ---------------------------------------------------------------- time: live run, slow motion, review
// The physics only ever moves forward in fixed 2 ms steps (and is recorded). app.viewT is the moment on
// screen: it trails the physics by less than one step while playing, or sits anywhere in the recorded
// last 20 s while reviewing. Between two steps the display is interpolated; the physics is not.
function rewind(sec) {
  const h = app.runner.history;
  app.playing = false; updatePlay();
  app.viewT = Math.max(h.first, app.viewT - sec);
  hideCollapse();
}

function reviewing() { return !app.watch && app.viewT < app.sim.time - 1e-9; }

/** Throw away the run after the displayed moment and continue the physics exactly from there. */
function branchHere() {
  if (!reviewing()) return;
  const h = app.runner.history, i = h.index(app.viewT + 1e-9);
  app.runner.resumeAt(i);
  app.viewT = app.sim.time;
  app.plots.truncate(app.viewT);
  app.runner.events.list = app.runner.events.list.filter(e => e.t <= app.viewT + 1e-9);
  app.tlEvents = app.tlEvents.filter(e => e.t <= app.viewT + 1e-9);
  app.snaps = app.runner.events.list.filter(e => EVENT_STYLE[e.type]?.headline).length;
  const ol = $('#eventlog ol');
  ol.innerHTML = '';
  for (const e of app.runner.events.list) renderEventItem(ol, e);
  hideCollapse();
}

function stepView(dir) {
  const h = app.runner.history;
  app.playing = false; updatePlay();
  if (dir < 0) { const i = h.index(app.viewT - 1e-9); app.viewT = h.time(Math.max(0, app.viewT > h.time(i) + 1e-9 ? i : i - 1)); return; }
  if (reviewing()) { app.viewT = h.time(Math.min(h.n - 1, h.index(app.viewT + 1e-9) + 1)); return; }
  stepN(1); app.viewT = app.sim.time;
}

function replayFlashes(t0, t1) {
  for (const e of app.runner.events.list) {
    if (e.t <= t0 || e.t > t1) continue;
    const st = EVENT_STYLE[e.type];
    if (st.headline || ['touchdown', 'saturation', 'gst_release'].includes(e.type)) app.scene.flash(e, st);
    if (st.headline) { toast(e, st); if (app.slowmo) app.slowUntil = performance.now() + 700; }
  }
}

function togglePlay() {
  if (app.frozen) setFrozen(false);
  app.playing = !app.playing;
  if (app.playing && app.collapseShown && !reviewing()) return void (app.playing = false, updatePlay());
  updatePlay();
}
function updatePlay() { const b = $('#play'); b.textContent = app.playing ? '❚❚ Pause' : '▶ Play'; b.setAttribute('aria-label', app.playing ? 'Pause' : 'Play'); }

// ---------------------------------------------------------------- frame
function refreshFrame(force = false) {
  if (app.building || !app.sim) return;
  if (!app.watch && app.runner.history.n && app.viewT < app.sim.time - 1e-9) {
    app.sim.withView(app.runner.history.at(app.viewT), () => drawFrame(force));
  } else drawFrame(force);
}

function plotWindow() { return app.speed >= 1 ? 6 : Math.max(0.6, 6 * app.speed); }

function drawFrame(force) {
  const F = app.geom.frame();
  app.scene.update(app.sim, F);
  if (!$('#sidecard').hidden) app.side.draw(app.sim, F);
  if (!$('#drawer').hidden) { app.plots.redraw(app.watch ? undefined : app.viewT, app.watch ? (app.captureWin ?? 6) : plotWindow()); if (!$('#timeline').hidden) app.timeline.draw(); }
  if (app.editors && !$('#tab-gait').hidden) {
    const g = app.runner.gait;
    app.editors.forEach(e => { e.cursor = app.gaitRunning ? [g.legPhase(0), g.legPhase(1)] : [-1, -1]; e.draw(); });
  }
  const now = performance.now();
  if (force || !app.lastDom || now - app.lastDom > 100) {
    app.lastDom = now;
    updateMotorUI(); updateReadout(); updateSupport(); updateHint();
    $('#hypo').hidden = !app.sim.hypothetical;
    $('#evBadge').textContent = app.snaps ? `· ${app.snaps}` : '';
  }
}

function updateReadout() {
  const s = app.sim;
  let rt = app.rtRatio && app.playing && app.rtRatio < 0.9 * app.speed ? ` · running at ${app.rtRatio.toFixed(2)}×` : '';
  if (app.speed < 1 && !rt) rt = ` · slow motion ${app.speed}×`;
  // more than one physics step back = reviewing the recorded run (slow motion trails by less than a step)
  const behind = app.watch ? 0 : app.runner.history.last - app.viewT;
  const rev = behind > app.sim.dt + 1e-9;
  $('#branch').hidden = !(rev && !app.playing);
  $('#branch').title = `Discard the ${behind.toFixed(2)} s after this moment and continue the physics from here`;
  $('#transport').classList.toggle('reviewing', rev);
  const sc = $('#transport #scrub'), h = app.runner.history;
  if (!app.watch && h.n > 1 && document.activeElement !== sc) { sc.min = h.first; sc.max = h.last; sc.step = app.sim.dt; sc.value = app.viewT; }
  sc.disabled = !!app.watch;
  const T = app.watch ? s.time : app.viewT, dig = app.speed < 1 || !app.playing ? 3 : 2;
  $('#readout').innerHTML = s.mode === 'hung' ? `<b>${T.toFixed(dig)}</b> s${rt}`
    : `<b>${T.toFixed(dig)}</b> s<span class="xv"> · <b>${s.x.toFixed(2)}</b> m · <b>${s.vx.toFixed(2)}</b> m/s</span>${rt}`;
}

function updateHint() {
  let h = '';
  if (app.watch) h = '';
  else if (app.frozen) h = 'Frozen: set joints in the Lab tab. Press Play to let physics take over.';
  else if (app.mode === 'hung' && !app.touched && !app.gaitRunning) h = 'Drag a motor slider on the left to move a leg. Point at any joint or cable to see what moves it.';
  else if (app.mode !== 'hung' && !app.gaitRunning) h = 'Start a gait in the Gait tab, then lower the support to let the legs carry the robot.';
  else if (app.mode !== 'hung' && app.sim.gantry.fade >= 0.99 && app.sim.time > 3 && !app.touched) h = 'The support still carries most of the weight. Lower it (top left) to let the legs work.';
  $('#hint').textContent = h;
}

// ---------------------------------------------------------------- slow-motion video of a watched recording
/**
 * Renders the watched recording frame by frame (not in real time, so a busy or hidden tab cannot drop frames)
 * at `slow`× slow motion: 3D view with its labels, the side view, the open chart with a legend, and the event log.
 * Each frame is posted to the dev server (vite.config.js, /__capture), which writes captures/<id>/f_00000.jpg;
 * tools/capture_to_mp4.py joins them. Dev server only.
 */
async function captureWatch({ slow = 10, fps = 30, id } = {}) {
  const w = app.watch;
  if (!w) throw new Error('watch a recording first');
  const rec = w.rec;
  id = (id || rec.title).replace(/[^\w.-]+/g, '_').slice(0, 80) + `_x${slow}`;
  app.playing = false; updatePlay();
  app.plots.clear(); app.runner.events.reset(); $('#eventlog ol').innerHTML = ''; w.lastSample = -1;
  const dt = 1 / (fps * slow), n = Math.floor(rec.duration / dt) + 1;
  app.captureWin = Math.min(6, Math.max(1, rec.duration));
  const qid = encodeURIComponent(id);
  const post = async (url, body) => {
    const res = await fetch(url, { method: 'POST', body });
    if (!res.ok) throw new Error(`capture POST ${res.status}`);
  };
  await post(`/__capture?id=${qid}&meta=1`, JSON.stringify({ title: rec.title, slow, fps, frames: n, duration_s: rec.duration }));
  for (let k = 0; k < n; k++) {
    w.t = Math.min(k * dt, rec.duration); w.dirty = true;
    watchFrame(0);
    refreshFrame(true);
    app.scene.render();
    await new Promise(r => setTimeout(r, 0)); // let the chart commit its redraw
    app.scene.render();
    const blob = await captureComposite(slow);
    await post(`/__capture?id=${qid}&k=${k}`, blob);
  }
  app.captureWin = null;
  return { id, frames: n };
}

function captureComposite(slow) {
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
if (import.meta.env.DEV) window.__captureWatch = captureWatch;

// ---------------------------------------------------------------- main loop
let lastWall = performance.now(), rtWin = { sim: 0, wall: 0 };
function frame() {
  const now = performance.now();
  const wall = Math.min(0.1, (now - lastWall) / 1000);
  lastWall = now;
  advance(wall, now);
  refreshFrame();
  app.scene.render();
  requestAnimationFrame(frame);
}

/** Move the displayed time forward by `wall` seconds of real time at the chosen playback speed. */
function advance(wall, now = performance.now()) {
  if (app.building || !app.sim) return;
  if (app.watch) watchFrame(wall);
  else if (app.playing && !app.frozen) {
    const rate = app.speed * (now < app.slowUntil ? 0.1 : 1), sim = app.sim, dt = sim.dt, sub = ctrlSub();
    const v0 = app.viewT, wasReviewing = reviewing();
    let target = v0 + wall * rate;
    const t0 = performance.now();
    // advance the physics (fixed dt steps) only as far as the view needs it
    while (sim.time < target - 1e-12 && performance.now() - t0 < 14) {
      if (!stepN(Math.min(sub, Math.ceil((target - sim.time) / dt - 1e-9)))) break;
    }
    if (sim.time < target) target = sim.time; // could not keep up (or the robot fell): never show a guess
    app.viewT = Math.max(app.viewT, target);
    if (wasReviewing) replayFlashes(v0, app.viewT);
    rtWin.sim += app.viewT - v0; rtWin.wall += wall;
    if (rtWin.wall > 0.5) { app.rtRatio = rtWin.sim / rtWin.wall; rtWin = { sim: 0, wall: 0 }; }
  }
}

// ---------------------------------------------------------------- chrome wiring
function selectTab(name) {
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-selected', String(b.dataset.tab === name)));
  for (const t of ['motors', 'gait', 'lab']) $(`#tab-${t}`).hidden = t !== name;
}

function legend() {
  $('#keyMenu').innerHTML = `
    <h4>Three colours</h4>
    <div class="krow"><span class="sw" style="background:${PAL.drive}"></span>Blue: a motor you drive (hip, winch). Bigger = more torque, red = at its limit.</div>
    <div class="krow"><span class="sw" style="background:linear-gradient(90deg,#ffc838,#ff7519,#e50533)"></span>Amber to red: tension. Thicker = more force.</div>
    <div class="krow"><span class="sw" style="background:repeating-linear-gradient(90deg,#7d848d 0 5px,transparent 5px 9px)"></span>Grey dashed: slack cable.</div>
    <p>Joints without a motor are tinted by the cable that moves them; grey if the ground or gravity does.</p>
    <h4>The cables</h4>
    ${TENDONS.map(t => `<div class="krow"><b>${TENDON_STYLE[t].name}</b><span>${TENDON_STYLE[t].full}: ${TENDON_STYLE[t].role}.</span></div>`).join('')}
    <p>Point at any joint or cable in the 3D view to see its label.</p>`;
}

const popovers = [];
function popover(btn, menu) {
  popovers.push({ btn, menu });
  btn.addEventListener('click', e => {
    e.stopPropagation();
    const open = menu.hidden;
    for (const p of popovers) { p.menu.hidden = true; p.btn.setAttribute('aria-expanded', 'false'); }
    menu.hidden = !open;
    btn.setAttribute('aria-expanded', String(open));
  });
  menu.addEventListener('click', e => e.stopPropagation());
  document.addEventListener('click', () => { menu.hidden = true; btn.setAttribute('aria-expanded', 'false'); });
}

function chrome() {
  document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => selectTab(b.dataset.tab));
  document.querySelectorAll('#setup button').forEach(b => b.onclick = async () => {
    if (b.dataset.mode === app.mode) return;
    document.querySelectorAll('#setup button').forEach(x => x.setAttribute('aria-checked', String(x === b)));
    app.mode = b.dataset.mode;
    await buildSim();
  });
  $('#model').onchange = async e => { app.model = e.target.value; await buildSim(); };
  popover($('#viewBtn'), $('#viewMenu'));
  popover($('#keyBtn'), $('#keyMenu'));
  segmented($('#cadSeg'), 'v', v => { app.scene.opts.cad = v; app.scene.applyOpts(); });
  segmented($('#lblSeg'), 'v', v => { app.scene.opts.labels = v; });
  $('#vSchem').onchange = e => { app.scene.opts.schematic = e.target.checked; app.scene.applyOpts(); };
  $('#vSide').onchange = e => { $('#sidecard').hidden = !e.target.checked; };
  $('#vFollow').onchange = e => { app.scene.opts.follow = e.target.checked; };
  $('#camReset').onclick = () => app.scene.frontView();
  segmented($('#sideLeg'), 'leg', v => { app.side.leg = v; });
  segmented($('#plotLeg'), 'leg', v => { app.plots.setLeg(v); });
  $('#hypo').onclick = () => selectTab('lab');
  $('#play').onclick = togglePlay;
  $('#step').onclick = () => {
    if (app.watch) { app.playing = false; updatePlay(); app.watch.t = Math.min(app.watch.rec.duration, app.watch.t + app.sim.dt); app.watch.dirty = true; return; }
    stepView(1);
  };
  $('#stepBack').onclick = () => {
    if (app.watch) { app.playing = false; updatePlay(); app.watch.t = Math.max(0, app.watch.t - app.sim.dt); app.watch.dirty = true; return; }
    stepView(-1);
  };
  $('#branch').onclick = branchHere;
  $('#transport #scrub').oninput = e => { if (app.watch) return; app.playing = false; updatePlay(); app.viewT = +e.target.value; };
  $('#reset').onclick = () => resetSim();
  $('#rewind').onclick = () => { if (app.watch) { app.watch.t = Math.max(0, app.watch.t - 1); app.watch.dirty = true; } else rewind(1.0); };
  segmented($('#speedSeg'), 's', v => { app.speed = +v; });
  $('#slowmo').onchange = e => { app.slowmo = e.target.checked; };
  $('#drawerBtn').onclick = () => {
    const d = $('#drawer'); d.hidden = !d.hidden;
    if (!d.hidden) app.plots.show(app.plots.active);
    $('#drawerBtn').setAttribute('aria-expanded', String(!d.hidden));
    requestAnimationFrame(() => { app.plots.resize(); app.plots.redraw(); });
  };
  $('#clearEv').onclick = () => { $('#eventlog ol').innerHTML = ''; };
  window.addEventListener('keydown', e => {
    if (['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(e.target.tagName) && e.code === 'Space') return;
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
    if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
    const sp = { 1: '0.1', 2: '0.25', 3: '0.5', 4: '1' }[e.key];
    if (sp) document.querySelector(`#speedSeg [data-s="${sp}"]`).click();
    if (e.key === 'ArrowLeft') { e.preventDefault(); $('#stepBack').click(); }
    if (e.key === 'ArrowRight') { e.preventDefault(); $('#step').click(); }
    if (e.key === 'r' && !e.ctrlKey && !e.metaKey && !e.altKey) resetSim();
  });
}

// ---------------------------------------------------------------- boot
(async () => {
  try {
    app.mj = await loadMujoco();
    A = await loadAssets();
    const modelIds = Object.keys(A.robot.models);
    app.model = A.robot.models[A.robot.default_model] ? A.robot.default_model : modelIds[0];
    const modelSel = $('#model');
    modelSel.innerHTML = modelIds.map(id => `<option value="${id}">${A.robot.models[id].label || id}</option>`).join('');
    modelSel.value = app.model;
    configureRobot(A.robot, app.model);
    app.scene = new Scene3D($('#view3d'));
    app.side = new Side2D($('#side2d'));
    app.plots = new Plots($('#plots'), $('#plotTabs'), [{ title: 'Gait timeline', el: $('#timeline') }]);
    app.tlEvents = [];
    app.timeline = new Timeline($('#timeline'), {
      getKeys: kind => effectiveGait()[kind],
      getT: () => app.gait.T,
      onChange: (kind, keys) => { app.gait[kind] = kind === 'hip' ? unshapeHip(keys) : unshapeWinch(keys); gaitChanged(); },
      getCursor: () => (app.gaitRunning && app.runner.isKeyframe ? app.runner.gait.legPhase(0) : -1),
      getFeet: () => app.editors?.[0]?.trace || [[], []],
      getEvents: () => app.tlEvents,
      getMaxSpeed: kind => app.sim.noLoadSpeed(J[kind](SIDES[0])),
    });
    chrome();
    legend();

    setGaitFromPreset(app.gaitName);
    await loadRecordingIndex();
    await buildSim();
    buildGaitTab();
    buildLabTab();
    updatePlay();
    window.app = app; // debugging handle
    app._stepN = stepN; app._refresh = refreshFrame; app._export = exportPayload; app._watchFrame = watchFrame; app._advance = advance; app._py = () => pyDict(effectiveGait());
    requestAnimationFrame(frame);
  } catch (err) {
    console.error(err);
    $('#loading').hidden = false;
    $('#loading').textContent = `Could not start: ${err.message}. The website needs the generated bundle/ (see README, "Setup and Run").`;
  }
})();
