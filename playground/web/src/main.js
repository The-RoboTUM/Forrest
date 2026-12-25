// Forrest gait playground: orchestrates MuJoCo WASM plant, runner, views, time-travel, and UI panels.

import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/500.css';
import '@fontsource/ibm-plex-sans/600.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import './style.css';
import loadMujoco from '@mujoco/mujoco';
import { ForrestSim } from './core/forrest.js';
import { Runner, ctrlSub } from './core/runner.js';
import { gaitDefaults } from './core/gait.js';
import { Recording, applyRecordedState } from './core/recording.js';
import { EVENT_STYLE } from './core/events.js';
import { FrameGeom, tendonStyle, PAL } from './view/geom.js';
import { Scene3D } from './view/scene3d.js';
import { Side2D } from './view/side2d.js';
import { Plots } from './view/plots.js';
import { Timeline } from './ui/timeline.js';
import { $, el, makeOption, segmented, defaultShape, effectiveGait, applyEditedCurve } from './app/dom.js';
import { buildMotorsTab, updateMotorUI } from './app/motorsPanel.js';
import { buildGaitTab, exportPayload, pyDict } from './app/gaitPanel.js';
import { buildLabTab, syncLabInputs, syncLabControls, setFrozen } from './app/labPanel.js';
import { captureWatch } from './app/capture.js';

const ASSETS = './';

// Explicit UI runMode: 'interactive' | 'gait' | 'replay' | 'watch' | 'frozen'
const app = {
  model: 'proposed', mode: 'hung', runMode: 'interactive', preFreezeMode: 'interactive',
  playing: true, speed: 1, slowmo: false, slowUntil: 0,
  autoPause: true, collapseShown: false, collapseLocked: false,
  touched: false, gaitName: 'v5e', building: false, gaitStatusKey: null,
  shape: defaultShape(), snaps: 0, source: 'table', watch: null, tlEvents: [],
};
let A, buildSeq = 0, watchSeq = 0;

// Shared context passed to panel modules
const ctx = {
  app,
  get A() { return A; },
  selectTab,
  startGait,
  stopGait,
  startReplay,
  startWatch,
  stopWatch,
  watchFrame,
  unfreeze: () => { if (app.runMode === 'frozen') setFrozen(ctx, false); },
  resetSim,
  branchHere,
  gaitChanged,
  setGaitFromPreset,
  updateEditors,
  syncGaitButtons,
  updatePlay,
  refreshFrame,
  openDrawer,
  toastText,
  getRecording,
};

// ---------------------------------------------------------------- assets + sim lifecycle
async function fetchJson(url) { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); }
async function loadAssets() {
  const [robot, gaits, vjson, vbin] = await Promise.all([
    fetchJson(ASSETS + 'robot.json'), fetchJson(ASSETS + 'gaits.json'),
    fetchJson(ASSETS + 'visual.json'), fetch(ASSETS + 'visual.bin').then(r => r.arrayBuffer()),
  ]);
  const hulls = [...new Set(Object.values(robot.models).flatMap(m => m.collision_meshes))];
  const meshes = Object.fromEntries(await Promise.all(hulls.map(async f => [f, new Uint8Array(await (await fetch(ASSETS + 'meshes/' + f)).arrayBuffer())])));
  return { robot, gaits: gaits.gaits, visual: { json: vjson, bin: vbin }, meshes, xml: {} };
}

async function buildSim() {
  const seq = ++buildSeq;
  app.building = true;
  if (app.runMode === 'frozen') setFrozen(ctx, false);
  const wasWatch = app.runMode === 'watch';
  const wasReplay = app.runMode === 'replay';
  if (wasWatch) stopWatch({ reset: false, rebuildGait: false });
  if (wasReplay) stopGait();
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
    const prevTendons = prev ? prev.tendons.join(',') : '';
    const prevGantry = prev && prev.mode !== 'hung' ? { fade: prev.gantry.fade, z: prev.gantry.z } : null;
    const prevOverrides = prev ? Object.entries(prev.overrides).map(([k, v]) => [k, { ...v }]) : [];
    const nextSim = new ForrestSim(app.mj, {
      xml: A.xml[key], meshes: A.meshes, plant: A.robot.models[app.model],
      conventions: A.robot.conventions, mode: app.mode, model: app.model,
    });
    prev?.dispose();
    app.sim = nextSim;
    if (prevGantry && app.mode !== 'hung') Object.assign(app.sim.gantry, prevGantry);
    for (const [k, v] of prevOverrides) if (k in app.sim.ten) app.sim.setOverride(k, v);
    app.runner = new Runner(app.sim, effectiveGait(app.gait, app.shape, app));
    app.geom = new FrameGeom(app.sim);
    app.scene.build(app.sim, app.geom, A.visual);
    if (!app.plots || app.sim.tendons.join(',') !== prevTendons) {
      const leg = app.plots?.leg || 'l';
      app.plots?.destroy();
      app.plots = new Plots($('#plots'), $('#plotTabs'), app.sim.tendons, [{ title: 'Gait timeline', el: $('#timeline') }]);
      app.plots.setLeg(leg);
      legend();
      if ($('#tab-lab').children.length) buildLabTab(ctx);
    } else {
      syncLabInputs(ctx);
      syncLabControls(ctx);
    }
    buildMotorsTab(ctx);
    buildSupport();
    if ($('#tab-gait').children.length && (wasWatch || wasReplay || app.source === 'recording')) buildGaitTab(ctx);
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
  if (app.runMode === 'watch' && !keepSource) {
    app.watch.t = 0; app.watch.prevT = 0; app.watch.dirty = true; app.watch.lastSample = -1;
    app.plots.clear(); r.events.reset(); $('#eventlog ol').innerHTML = '';
    return;
  }
  if (app.runMode === 'frozen') setFrozen(ctx, false);
  const motionOn = app.runMode === 'gait' || app.runMode === 'replay';
  r.gaitOn = motionOn;
  const replayingNow = app.runMode === 'replay';
  if (!keepSource && !replayingNow) r.setGait(effectiveGait(app.gait, app.shape, app), { restart: true });
  for (const mo of r.manual) mo.on = false;
  r.reset({ launch: motionOn && (replayingNow || (app.mode !== 'hung' && !!app.gait.launch && app.launchOn !== false)) });
  app.viewT = app.sim.time;
  app.plots.clear();
  app.editors?.forEach(e => { e.trace = [[], []]; });
  $('#eventlog ol').innerHTML = '';
  app.snaps = 0;
  app.tlEvents = [];
  hideCollapse();
  refreshFrame(true);
}

// ---------------------------------------------------------------- gait + watch lifecycle
function setGaitFromPreset(name) {
  app.gaitName = name;
  app.gait = { ...gaitDefaults(A.robot.conventions), ...structuredClone(A.gaits[name]) };
  if (!(Number.isFinite(app.gait.T_start) && app.gait.T_start > 0)) app.gait.T_start = app.gait.T;
  app.shape = defaultShape();
  app.launchOn = !!app.gait.launch;
  app.gateOn = !!app.gait.gate;
}

function gaitChanged() { branchHere(); app.runner.setGait(effectiveGait(app.gait, app.shape, app)); updateEditors(); }
function startGait() {
  if (app.runMode === 'watch') stopWatch({ reset: false });
  if (app.runMode === 'frozen') setFrozen(ctx, false);
  app.runMode = 'gait';
  app.playing = true;
  updatePlay();
  resetSim();
  syncGaitButtons();
}
function stopGait() {
  if (app.runMode === 'frozen') setFrozen(ctx, false);
  const wasReplay = app.runMode === 'replay';
  if (app.runMode === 'gait' || app.runMode === 'replay') app.runMode = 'interactive';
  app.runner.gaitOn = false;
  if (wasReplay || !app.runner.isKeyframe) {
    app.runner.setGait(effectiveGait(app.gait, app.shape, app), { restart: true });
    app.runner.history.clear();
    app.runner._record();
    app.viewT = app.sim.time;
    app.plots.clear();
  }
  syncGaitButtons();
}
function startReplay(makeSource) {
  if (app.runMode === 'watch') stopWatch({ reset: false, rebuildGait: false });
  if (app.runMode === 'frozen') setFrozen(ctx, false);
  app.runner.setSource(makeSource);
  app.runMode = 'replay';
  app.playing = true;
  updatePlay();
  resetSim({ keepSource: true });
  buildGaitTab(ctx);
}

function updateEditors() {
  if (!app.editors?.length) return;
  const g = effectiveGait(app.gait, app.shape, app);
  app.editors[0].set(g.hip, g.smooth ?? 0.025);
  app.editors[1].set(g.winch, g.smooth ?? 0.025);
}

function syncGaitButtons() {
  const b = $('#gaitBtn');
  const active = app.runMode === 'gait';
  if (b) { b.textContent = active ? 'Stop gait (motors hold)' : `Start gait “${app.gaitName}”`; b.classList.toggle('primary', !active); }
}

async function loadRecordingIndex() {
  const load = async (url, base) => {
    try {
      const data = await fetchJson(url);
      return (data.recordings || []).map(r => ({ ...r, url: base + r.file }));
    } catch {
      return [];
    }
  };
  const [builtIn, user] = await Promise.all([
    load(ASSETS + 'recordings/index.json', ASSETS + 'recordings/'),
    load('./user-recordings/index.json', './user-recordings/'),
  ]);
  const byFile = new Map();
  for (const r of builtIn) byFile.set(r.file, r);
  for (const r of user) byFile.set(r.file, r);
  A.recIndex = [...byFile.values()].sort((a, b) => a.kind.localeCompare(b.kind) || a.title.localeCompare(b.title));
}
async function getRecording(file) {
  A.recCache ||= {};
  const entry = (A.recIndex || []).find(r => r.file === file);
  const url = entry?.url || (ASSETS + 'recordings/' + file);
  return (A.recCache[url] ||= new Recording(await fetchJson(url)));
}

async function startWatch() {
  const seq = ++watchSeq;
  const prevGantryOn = app.watch ? app.watch.gantryOn : null;
  let rec;
  try {
    rec = await getRecording(app.recFile);
  } catch (err) {
    toastText(`Could not load recording: ${err.message}`);
    return;
  }
  if (seq !== watchSeq) return;
  if (app.runMode === 'frozen') setFrozen(ctx, false);
  if (app.runMode === 'gait' || app.runMode === 'replay') stopGait();
  if (app.mode === 'hung') {
    app.mode = 'pitch';
    document.querySelectorAll('#setup button').forEach(x => x.setAttribute('aria-checked', String(x.dataset.mode === 'pitch')));
    await buildSim();
    if (seq !== watchSeq) return;
    toastText('Switched to "Ground, torso can tip" to show the recorded body motion.');
  }
  const gantryOn = prevGantryOn ?? app.sim.gantry.on;
  app.runMode = 'watch';
  app.watch = { rec, t: 0, prevT: 0, dirty: true, lastSample: -1, gantryOn };
  app.sim.gantry.on = false;
  $('#support').hidden = true;
  app.runner.events.reset();
  app.plots.clear();
  $('#eventlog ol').innerHTML = '';
  app.playing = true; updatePlay();
  syncLabControls(ctx);
  if (app.source === 'recording') buildGaitTab(ctx);
}

function stopWatch({ reset = true, rebuildGait = true } = {}) {
  watchSeq++;
  if (app.watch && app.sim) app.sim.gantry.on = app.watch.gantryOn;
  app.watch = null;
  if (app.runMode === 'watch') app.runMode = 'interactive';
  if (app.sim) app.sim.rigHelpers = null;
  $('#support').hidden = app.mode === 'hung';
  syncLabControls(ctx);
  if (reset) resetSim();
  if (rebuildGait && app.source === 'recording') buildGaitTab(ctx);
}

function watchFrame(wall) {
  const w = app.watch, sim = app.sim;
  if (app.playing) { w.t += wall * app.speed; w.dirty = true; }
  if (w.t >= w.rec.duration) { w.t = w.rec.duration; if (app.playing) { app.playing = false; updatePlay(); } }
  if (!w.dirty) return;
  w.dirty = false;
  const prevT = w.prevT ?? w.t;
  applyRecordedState(sim, w.rec, w.t);
  sim.d.time = w.t;
  const hp = w.rec.helpers;
  sim.rigHelpers = hp ? [w.rec.lerp(hp.speed_force_N, w.t), w.rec.lerp(hp.pitch_torque_Nm, w.t), hp.body_weight_N] : null;
  if (w.t < w.lastSample - 1e-9) {
    // Scrubbed backwards: keep plots monotonic and re-prime stateful event detectors.
    app.plots.truncate(w.t);
    app.runner.events.list = app.runner.events.list.filter(e => e.t <= w.t + 1e-9);
    rerenderEventLog();
    app.runner.events.prime({ quiet: false });
    w.lastSample = w.t;
    w.prevT = w.t;
  } else {
    app.runner.events.update(Math.max(0, w.t - prevT));
    w.prevT = w.t;
    const ev = app.runner.events.take();
    if (ev.length) onEvents(ev);
    if (w.lastSample < 0 || w.t - w.lastSample >= 0.01) { app.plots.sample(sim); w.lastSample = w.t; }
  }
  const sc = $('#watchScrub');
  if (sc) {
    if (document.activeElement !== sc) sc.value = w.rec.duration > 0 ? w.t / w.rec.duration : 0;
    $('#watchScrubV').textContent = `${w.t.toFixed(2)} s`;
  }
}

// ---------------------------------------------------------------- support card
function buildSupport() {
  const c = $('#support');
  c.hidden = app.mode === 'hung';
  if (c.hidden) return;
  const g = app.sim.gantry;
  c.innerHTML = `<div class="t">Support from above <span id="supPct"></span></div><div class="s" id="supTxt"></div>
    <input type="range" min="0" max="100" step="1" value="${Math.round(g.fade * 100)}" id="supSl" aria-label="Support">
    <details class="sub"><summary>Hold height</summary><div class="sl" style="grid-template-columns:1fr 70px"><input type="range" min="0.85" max="1.45" step="0.005" value="${(g.z - app.sim.floorZ).toFixed(3)}" id="supZ" aria-label="Hold height"><span class="v" id="supZv"></span></div></details>`;
  $('#supSl').oninput = e => { branchHere(); g.fade = +e.target.value / 100; app.touched = true; };
  $('#supZ').oninput = e => { branchHere(); g.z = app.sim.floorZ + +e.target.value; $('#supZv').textContent = `${(+e.target.value).toFixed(2)} m`; };
  $('#supZv').textContent = `${(g.z - app.sim.floorZ).toFixed(2)} m`;
}

function updateSupport() {
  if (app.mode === 'hung' || !$('#supPct')) return;
  const g = app.sim.gantry;
  $('#supPct').textContent = `${Math.round(g.fade * 100)} %`;
  $('#supTxt').textContent = g.fade > 0 ? `Carries ${g.force.toFixed(0)} N of the robot's ${app.sim.weight.toFixed(0)} N; the legs carry the rest.` : 'Off: the legs carry the whole robot.';
}

// ---------------------------------------------------------------- stepping, events, time-travel
function stepN(n) {
  const r = app.runner, sim = app.sim, sub = ctrlSub(sim), J = sim.roles;
  for (let i = 0; i < n; i++) {
    r.step();
    app.plots.sample(sim);
    if (r.k % sub === 0 && app.runMode === 'gait' && app.editors?.length) {
      for (let leg = 0; leg < 2; leg++) {
        const s = sim.sides[leg], ph = r.gait.legPhase(leg), loaded = sim.footF[leg][2] > 10;
        app.editors[0].pushTrace(leg, ph, sim.q(J.hip(s)), loaded);
        app.editors[1].pushTrace(leg, ph, sim.q(J.winch(s)), loaded);
      }
    }
    const ev = r.events.take();
    if (ev.length) onEvents(ev);
    const why = sim.collapsed();
    if (why && app.autoPause && !app.collapseShown) { app.viewT = sim.time; showCollapse(why); return false; }
  }
  return true;
}

function renderEventItem(ol, e) {
  const st = EVENT_STYLE[e.type];
  const li = document.createElement('li');
  li.style.borderLeftColor = st.color;
  if (!st.headline) li.className = 'minor';
  const span = document.createElement('span');
  span.className = 'num';
  span.textContent = `${e.t.toFixed(3)} s`;
  li.append(span, e.text.trim());
  ol.prepend(li);
  if (ol.children.length > 250) ol.lastChild.remove();
}

function rerenderEventLog() {
  const ol = $('#eventlog ol');
  ol.innerHTML = '';
  for (const e of app.runner.events.list) renderEventItem(ol, e);
}

function onEvents(evs) {
  app.plots.addEvents(evs);
  const ol = $('#eventlog ol');
  for (const e of evs) {
    const st = EVENT_STYLE[e.type];
    renderEventItem(ol, e);
    if (st.headline || ['touchdown', 'saturation', 'gst_release'].includes(e.type)) app.scene.flash(e, st);
    if (app.runMode === 'gait' && (st.headline || e.type === 'touchdown')) {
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
  $('#drawer').hidden = false;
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
  if (why.startsWith('base height')) return `the body sank below ${app.sim.conv.fall.min_base_height_m} m`;
  if (why.startsWith('torso pitch')) return 'the torso tipped over';
  return why;
}

function showCollapse(why) {
  app.playing = false; updatePlay(); app.collapseShown = true; app.collapseLocked = true;
  const c = $('#collapse');
  c.hidden = false;
  c.innerHTML = '';
  const msg = document.createElement('span');
  msg.textContent = `The robot fell at ${app.sim.time.toFixed(2)} s: ${humanWhy(why)}.`;
  const bRew = el('<button id="cRew">Back 1 s</button>');
  const bReset = el('<button id="cReset">Restart</button>');
  const bGo = el('<button id="cGo">Keep going</button>');
  c.append(msg, bRew, bReset, bGo);
  bRew.onclick = () => rewind(1.0);
  bReset.onclick = () => resetSim();
  bGo.onclick = () => { c.hidden = true; app.collapseLocked = false; app.playing = true; updatePlay(); };
}
function hideCollapse() { $('#collapse').hidden = true; app.collapseShown = false; app.collapseLocked = false; }

function rewind(sec) {
  const h = app.runner.history;
  app.playing = false; updatePlay();
  app.viewT = Math.max(h.first, app.viewT - sec);
  hideCollapse();
}
function reviewing() { return app.runMode !== 'watch' && app.viewT < app.sim.time - 1e-9; }

function branchHere() {
  if (!reviewing()) return;
  const h = app.runner.history, i = h.index(app.viewT + 1e-9);
  app.runner.resumeAt(i);
  app.viewT = app.sim.time;
  app.plots.truncate(app.viewT);
  app.editors?.forEach(e => { e.trace = [[], []]; });
  app.runner.events.list = app.runner.events.list.filter(e => e.t <= app.viewT + 1e-9);
  app.tlEvents = app.tlEvents.filter(e => e.t <= app.viewT + 1e-9);
  app.snaps = app.runner.events.list.filter(e => EVENT_STYLE[e.type]?.headline).length;
  rerenderEventLog();
  hideCollapse();
}

function stepView(dir) {
  const h = app.runner.history;
  app.playing = false; updatePlay();
  if (dir < 0) { const i = h.index(app.viewT - 1e-9); app.viewT = h.time(Math.max(0, app.viewT > h.time(i) + 1e-9 ? i : i - 1)); return; }
  if (reviewing()) { app.viewT = h.time(Math.min(h.n - 1, h.index(app.viewT + 1e-9) + 1)); return; }
  if (app.runMode === 'frozen') setFrozen(ctx, false);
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
  if (app.runMode === 'frozen') setFrozen(ctx, false);
  app.playing = !app.playing;
  if (app.playing && app.collapseLocked && !reviewing()) return void (app.playing = false, updatePlay());
  updatePlay();
}
function updatePlay() { const b = $('#play'); b.textContent = app.playing ? '❚❚ Pause' : '▶ Play'; b.setAttribute('aria-label', app.playing ? 'Pause' : 'Play'); }

// ---------------------------------------------------------------- render + loop
function refreshFrame(force = false) {
  if (app.building || !app.sim) return;
  if (app.runMode !== 'watch' && app.runner.history.n && app.viewT < app.sim.time - 1e-9) {
    app.sim.withView(app.runner.history.at(app.viewT), () => drawFrame(force));
  } else drawFrame(force);
}

function plotWindow() { return app.speed >= 1 ? 6 : Math.max(0.6, 6 * app.speed); }

function drawFrame(force) {
  const F = app.geom.frame();
  const watching = app.runMode === 'watch';
  app.scene.update(app.sim, F);
  if (!$('#sidecard').hidden) app.side.draw(app.sim, F);
  if (!$('#drawer').hidden) { app.plots.redraw(watching ? undefined : app.viewT, watching ? (app.captureWin ?? 6) : plotWindow()); if (!$('#timeline').hidden) app.timeline.draw(); }
  if (app.editors && !$('#tab-gait').hidden) {
    const g = app.runner.gait;
    app.editors.forEach(e => { e.cursor = app.runMode === 'gait' ? [g.legPhase(0), g.legPhase(1)] : [-1, -1]; e.draw(); });
  }
  const now = performance.now();
  if (force || !app.lastDom || now - app.lastDom > 100) {
    app.lastDom = now;
    updateMotorUI(ctx); updateReadout(); updateSupport(); updateHint();
    $('#hypo').hidden = !app.sim.hypothetical;
    $('#evBadge').textContent = app.snaps ? `· ${app.snaps}` : '';
  }
}

function updateReadout() {
  const s = app.sim, watching = app.runMode === 'watch';
  let rt = app.rtRatio && app.playing && app.rtRatio < 0.9 * app.speed ? ` · running at ${app.rtRatio.toFixed(2)}×` : '';
  if (app.speed < 1 && !rt) rt = ` · slow motion ${app.speed}×`;
  const behind = watching ? 0 : app.runner.history.last - app.viewT;
  const rev = behind > app.sim.dt + 1e-9;
  $('#branch').hidden = !(rev && !app.playing);
  $('#branch').title = `Discard the ${behind.toFixed(2)} s after this moment and continue the physics from here`;
  $('#transport').classList.toggle('reviewing', rev);
  const sc = $('#transport #scrub'), h = app.runner.history;
  if (!watching && h.n > 1 && document.activeElement !== sc) { sc.min = h.first; sc.max = h.last; sc.step = app.sim.dt; sc.value = app.viewT; }
  sc.disabled = watching;
  const T = watching ? s.time : app.viewT, dig = app.speed < 1 || !app.playing ? 3 : 2;
  $('#readout').innerHTML = s.mode === 'hung' ? `<b>${T.toFixed(dig)}</b> s${rt}`
    : `<b>${T.toFixed(dig)}</b> s<span class="xv"> · <b>${s.x.toFixed(2)}</b> m · <b>${s.vx.toFixed(2)}</b> m/s</span>${rt}`;
}

function updateHint() {
  let h = '';
  const motionOn = app.runMode === 'gait' || app.runMode === 'replay';
  if (app.runMode === 'watch') h = '';
  else if (app.runMode === 'frozen') h = 'Frozen: set joints in the Lab tab. Press Play to let physics take over.';
  else if (app.mode === 'hung' && !app.touched && !motionOn) h = 'Drag a motor slider on the left to move a leg. Point at any joint or cable to see what moves it.';
  else if (app.mode !== 'hung' && !motionOn) h = 'Start a gait in the Gait tab, then lower the support to let the legs carry the robot.';
  else if (app.mode !== 'hung' && app.sim.gantry.fade >= 0.99 && app.sim.time > 3 && !app.touched) h = 'The support still carries most of the weight. Lower it (top left) to let the legs work.';
  $('#hint').textContent = h;
}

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

function advance(wall, now = performance.now()) {
  if (app.building || !app.sim) return;
  if (app.runMode === 'watch') watchFrame(wall);
  else if (app.playing && app.runMode !== 'frozen') {
    const rate = app.speed * (now < app.slowUntil ? 0.1 : 1), sim = app.sim, dt = sim.dt, sub = ctrlSub(sim);
    const v0 = app.viewT, wasReviewing = reviewing();
    let target = v0 + wall * rate;
    const t0 = performance.now();
    while (sim.time < target - 1e-12 && performance.now() - t0 < 14) {
      if (!stepN(Math.min(sub, Math.ceil((target - sim.time) / dt - 1e-9)))) break;
    }
    if (sim.time < target) target = sim.time;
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
  const menu = $('#keyMenu');
  menu.innerHTML = `
    <h4>Three colours</h4>
    <div class="krow"><span class="sw" style="background:${PAL.drive}"></span>Blue: a motor you drive (hip, winch). Bigger = more torque, red = at its limit.</div>
    <div class="krow"><span class="sw" style="background:linear-gradient(90deg,#ffc838,#ff7519,#e50533)"></span>Amber to red: tension. Thicker = more force.</div>
    <div class="krow"><span class="sw" style="background:repeating-linear-gradient(90deg,#7d848d 0 5px,transparent 5px 9px)"></span>Grey dashed: slack cable.</div>
    <p>Joints without a motor are tinted by the cable that moves them; grey if the ground or gravity does.</p>
    <h4>The cables</h4>`;
  for (const t of app.sim.tendons) {
    const st = tendonStyle(t);
    const row = el('<div class="krow"><b></b><span></span></div>');
    row.querySelector('b').textContent = st.name;
    row.querySelector('span').textContent = `${st.full}: ${st.role}.`;
    menu.appendChild(row);
  }
  menu.appendChild(el('<p>Point at any joint or cable in the 3D view to see its label.</p>'));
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
    if (app.runMode === 'watch') { app.playing = false; updatePlay(); app.watch.t = Math.min(app.watch.rec.duration, app.watch.t + app.sim.dt); app.watch.dirty = true; return; }
    stepView(1);
  };
  $('#stepBack').onclick = () => {
    if (app.runMode === 'watch') { app.playing = false; updatePlay(); app.watch.t = Math.max(0, app.watch.t - app.sim.dt); app.watch.dirty = true; return; }
    stepView(-1);
  };
  $('#branch').onclick = branchHere;
  $('#transport #scrub').oninput = e => { if (app.runMode === 'watch') return; app.playing = false; updatePlay(); app.viewT = +e.target.value; };
  $('#reset').onclick = () => resetSim();
  $('#rewind').onclick = () => { if (app.runMode === 'watch') { app.watch.t = Math.max(0, app.watch.t - 1); app.watch.dirty = true; } else rewind(1.0); };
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
    modelSel.innerHTML = '';
    for (const id of modelIds) modelSel.appendChild(makeOption(id, A.robot.models[id].label || id, id === app.model));
    app.scene = new Scene3D($('#view3d'));
    app.side = new Side2D($('#side2d'));
    app.timeline = new Timeline($('#timeline'), {
      getKeys: kind => effectiveGait(app.gait, app.shape, app)[kind],
      getT: () => app.gait.T,
      onChange: (kind, keys) => { applyEditedCurve(app, kind, keys); gaitChanged(); },
      getCursor: () => (app.runMode === 'gait' ? app.runner.gait.legPhase(0) : -1),
      getFeet: () => app.editors?.[0]?.trace || [[], []],
      getEvents: () => app.tlEvents,
      getMaxSpeed: kind => app.sim.noLoadSpeed(app.sim.roles[kind](app.sim.sides[0])),
    });
    chrome();

    setGaitFromPreset(app.gaitName);
    await loadRecordingIndex();
    await buildSim();
    buildGaitTab(ctx);
    buildLabTab(ctx);
    updatePlay();
    if (import.meta.env.DEV) {
      window.app = app;
      window.__captureWatch = opts => captureWatch(ctx, opts);
      app._stepN = stepN; app._refresh = refreshFrame; app._export = () => exportPayload(ctx);
      app._watchFrame = watchFrame; app._advance = advance; app._py = () => pyDict(ctx, effectiveGait(app.gait, app.shape, app));
    }
    requestAnimationFrame(frame);
  } catch (err) {
    console.error(err);
    $('#loading').hidden = false;
    $('#loading').textContent = `Could not start: ${err.message}. The website needs the generated bundle/ (see README, "Setup and Run").`;
  }
})();
