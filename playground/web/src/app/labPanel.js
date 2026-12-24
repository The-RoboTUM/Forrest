// Lab tab: hypothetical tendon overrides (kept synced with sim.overrides), Freeze & Pose using MuJoCo jnt_range, auto-pause.

import { tendonStyle } from '../view/geom.js';
import { $, DEG, el, slider, section } from './dom.js';

const POSE_JOINTS = [
  ['hip', 'Hip', [-60, 100]],
  ['winch', 'Winch', [-180, 40]],
  ['knee', 'Knee', [-90, 20]],
  ['ankle', 'Ankle', [-16, 92]],
  ['mtp', 'Toe base (j5)', [-20, 20]],
  ['toe', 'Toe (j6)', [-45, 150]],
];

export function buildLabTab(ctx) {
  const { app } = ctx;
  const box = $('#tab-lab');
  box.innerHTML = '';
  box.appendChild(el('<p class="lead">Experiments that are not the real hardware. Anything changed here turns on the magenta “hypothetical” badge, and exports record it separately.</p>'));

  const w = section(box, 'Change a tendon', 'rest length, stiffness, extra pull', true);
  w.appendChild(el('<div class="sl" style="grid-template-columns:110px 1fr"><label for="ovSide">Apply to</label><select id="ovSide"><option value="lr">both legs</option><option value="l">left leg</option><option value="r">right leg</option></select></div>'));
  const grid = el('<div class="ovr"><span class="h">Tendon</span><span class="h">Length (mm)</span><span class="h">Stiffness</span><span class="h">Pull (N)</span></div>');
  for (const t of app.sim.tendons) {
    const st = tendonStyle(t);
    const tn = document.createElement('span');
    tn.className = 'tn';
    const b = document.createElement('b'); b.textContent = st.name;
    const sm = document.createElement('small'); sm.textContent = st.full;
    tn.append(b, sm);
    grid.appendChild(tn);
    for (const [f, step, val, min, label] of [
      ['restDelta', '1', '0', null, `${st.name} length change`],
      ['kScale', '0.1', '1', null, `${st.name} stiffness factor`],
      ['pull', '50', '0', '0', `${st.name} extra pull`],
    ]) {
      const inp = document.createElement('input');
      inp.type = 'number'; inp.step = step; inp.value = val;
      if (min != null) inp.min = min;
      inp.dataset.t = t; inp.dataset.f = f;
      inp.setAttribute('aria-label', label);
      inp.addEventListener('change', () => applyOverridesFromUI(ctx));
      grid.appendChild(inp);
    }
  }
  w.appendChild(grid);
  w.appendChild(el('<p class="lead" style="margin-top:6px">Length + makes the tendon longer (more slack). Stiffness is a factor. Pull adds tension along the cable as if a virtual motor pulled it.</p>'));
  w.appendChild(el('<div class="btns"><button id="ovReset">Undo all tendon changes</button></div>'));
  $('#ovSide').onchange = () => applyOverridesFromUI(ctx);
  $('#ovReset').onclick = () => {
    grid.querySelectorAll('input').forEach(i => { i.value = i.dataset.f === 'kScale' ? '1' : '0'; });
    applyOverridesFromUI(ctx);
  };
  syncLabInputs(ctx);

  const p = section(box, 'Freeze and pose', 'set any joint by hand');
  p.appendChild(el('<p class="lead">Stops the physics so you can set any joint, including the ones only cables move, and read the cable tension at that pose. Poses can be physically impossible (the knee linkage is not enforced); pressing Play lets physics take over again.</p>'));
  p.appendChild(el('<div class="btns"><button id="freezeBtn">Freeze and pose</button><select id="poseLeg"><option value="l">left leg</option><option value="r">right leg</option></select></div><div id="poseSliders"></div>'));
  $('#freezeBtn').onclick = () => setFrozen(ctx, app.runMode !== 'frozen');
  $('#poseLeg').onchange = () => buildPose(ctx);
  syncLabControls(ctx);

  const c = section(box, 'When the robot falls');
  c.appendChild(el(`<label class="sl" style="grid-template-columns:auto 1fr"><input type="checkbox" id="autopause" ${app.autoPause ? 'checked' : ''}><span>Pause, so you can step back 1 s</span></label>`));
  $('#autopause').onchange = e => { app.autoPause = e.target.checked; };
}

/** Sync Lab DOM inputs from `app.sim.overrides` (e.g. after switching setup or robot model). */
export function syncLabInputs(ctx) {
  const { app } = ctx;
  const ovSide = $('#ovSide');
  if (!ovSide || !app.sim) return;
  const sides = ovSide.value.split('');
  document.querySelectorAll('.ovr input').forEach(i => {
    const t = i.dataset.t, f = i.dataset.f;
    const ov = sides.map(s => app.sim.overrides[`${s}_${t}`]).find(Boolean);
    if (f === 'restDelta') i.value = ov ? String(Math.round(ov.restDelta * 1000)) : '0';
    else if (f === 'kScale') i.value = ov ? String(ov.kScale) : '1';
    else if (f === 'pull') i.value = ov ? String(ov.pull) : '0';
  });
}

export function syncLabControls(ctx) {
  const { app } = ctx;
  const b = $('#freezeBtn');
  if (!b) return;
  b.disabled = app.runMode === 'watch';
  b.textContent = app.runMode === 'frozen' ? 'Unfreeze' : 'Freeze and pose';
}

export function setFrozen(ctx, on) {
  const { app } = ctx;
  if (app.runMode === 'watch') return;
  const was = app.runMode === 'frozen';
  if (on === was) return;
  if (on) {
    ctx.branchHere();
    app.preFreezeMode = app.runMode;
    app.runMode = 'frozen';
    app.playing = false;
    ctx.updatePlay();
  } else {
    app.runMode = app.preFreezeMode || 'interactive';
    if (app.sim) app.sim.d.qvel.fill(0);
  }
  syncLabControls(ctx);
  buildPose(ctx);
}

export function buildPose(ctx) {
  const { app } = ctx;
  const box = $('#poseSliders');
  if (!box) return;
  box.innerHTML = '';
  if (app.runMode !== 'frozen') return;
  const s = $('#poseLeg').value, sim = app.sim, J = sim.roles;
  for (const [k, label, fallbackDeg] of POSE_JOINTS) {
    const jname = J[k](s);
    const [loRad, hiRad] = sim.jointRange(jname, [fallbackDeg[0] / DEG, fallbackDeg[1] / DEG]);
    const lo = Math.round(loRad * DEG), hi = Math.round(hiRad * DEG);
    slider(box, {
      label, min: lo, max: hi, step: 0.5, value: sim.q(jname) * DEG, fmt: v => `${v.toFixed(1)}°`,
      oninput: v => {
        sim.setJoint(jname, v / DEG);
        sim.d.qvel.fill(0);
        sim.mj.mj_forward(sim.m, sim.d);
        sim.switchTendons(); sim.measure();
        ctx.refreshFrame(true);
      },
    });
  }
}

function applyOverridesFromUI(ctx) {
  const { app } = ctx;
  ctx.branchHere();
  const sides = $('#ovSide').value.split('');
  const vals = {};
  document.querySelectorAll('.ovr input').forEach(i => { (vals[i.dataset.t] ||= {})[i.dataset.f] = +i.value; });
  for (const s of app.sim.sides) for (const t of app.sim.tendons) {
    const v = vals[t];
    if (!v) continue;
    app.sim.setOverride(`${s}_${t}`, sides.includes(s) ? { restDelta: v.restDelta / 1000, kScale: v.kScale, pull: v.pull } : null);
  }
}
