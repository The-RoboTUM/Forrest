// Motors tab: direct motor sliders, live torque/envelope gauges, timed moves, and gait status banner.

import { $, DEG, el, slider, section } from './dom.js';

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

export function buildMotorsTab(ctx) {
  const { app } = ctx;
  const box = $('#tab-motors');
  box.innerHTML = '';
  app.gaitStatusKey = null;
  box.appendChild(el('<p class="lead">Four motors move the legs. Everything below the knee is moved only by cables and springs: drag a motor and watch which cables tighten.</p>'));
  box.appendChild(el('<div class="status" id="gaitStatus"></div>'));
  app.motorUI = [];
  for (const s of app.sim.sides) {
    const h = document.createElement('h3');
    h.textContent = `${s === 'l' ? 'Left' : 'Right'} leg`;
    box.appendChild(h);
    for (const m of MOTORS.filter(x => x.side === s)) app.motorUI.push(motorCard(ctx, box, m, true));
  }
  const more = section(box, 'Hip roll and sideways', 'held at 0, out of the side-view plane');
  for (const [i, kind] of [[0, 'roll'], [1, 'lat'], [4, 'roll'], [5, 'lat']]) {
    app.motorUI.push(motorCard(ctx, more, { i, side: app.sim.motorNames[i][0], kind }, false));
  }
  ctx.syncGaitButtons();
}

function motorCard(ctx, box, m, full) {
  const { app } = ctx;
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
    if (app.runMode === 'watch') return;
    ctx.branchHere();
    mo.on = true; mo.target = +inp.value / DEG; app.touched = true;
    if (!app.playing && app.runMode !== 'frozen') { app.playing = true; ctx.updatePlay(); }
  });
  card.querySelector('.back').onclick = () => { mo.on = false; };
  mo.speed = 300 / DEG;
  let goBtn = null;
  if (full) {
    const more = el('<details class="sub"><summary>Speed and timed moves</summary><div></div></details>');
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
    goBtn = f.querySelector('.go');
    when.onchange = () => { at.hidden = when.value === 'now'; at.value = when.value === 'phase' ? 0.6 : 0.5; };
    goBtn.onclick = () => {
      if (app.runMode === 'watch') return;
      ctx.branchHere();
      const r = app.runner, sim = app.sim;
      let start = sim.time;
      if (when.value === 'delay') start += Math.max(0, +at.value);
      if (when.value === 'phase') {
        if (app.runMode !== 'gait') { ctx.toastText('Start the gait first to time a move by gait phase.'); return; }
        const leg = m.side === 'l' ? 0 : 1;
        start += ((((+at.value - r.gait.legPhase(leg)) % 1) + 1) % 1) * r.gait.G.T;
      }
      r.addAction({ motor: m.i, target: +f.querySelector('.to').value / DEG, speed: Math.max(1, +f.querySelector('.sp').value) / DEG, start, duration: Math.max(0, +f.querySelector('.du').value), release: f.querySelector('.rel').value });
      app.touched = true;
      if (!app.playing && app.runMode !== 'frozen') { app.playing = true; ctx.updatePlay(); }
    };
  }
  return { m, card, inp, goBtn, val: card.querySelector('.mval'), chip: card.querySelector('.chip'), tq: card.querySelector('.tq'), back: card.querySelector('.back'), pend: card.querySelector('.pend') };
}

export function updateMotorUI(ctx) {
  const { app } = ctx;
  const sim = app.sim, r = app.runner, names = sim.motorNames;
  const watching = app.runMode === 'watch';
  const replay = app.runMode === 'replay';
  const motionOn = app.runMode === 'gait' || replay;
  for (const u of app.motorUI || []) {
    const n = names[u.m.i], mo = r.manual[u.m.i];
    const tq = sim.jointTorque(n);
    const peak = sim.jointPeak(n);
    const lim = sim.jointLimit(n);
    const sat = sim.jointSaturated(n);
    const actual = sim.q(n) * DEG, cmd = r.commanded[u.m.i] * DEG;
    if (document.activeElement !== u.inp) u.inp.value = mo.on ? mo.target * DEG : cmd;
    const tgt = mo.on ? mo.target * DEG : cmd;
    u.val.textContent = Math.abs(tgt - actual) > 3 ? `${actual.toFixed(0)}° → ${tgt.toFixed(0)}°` : `${actual.toFixed(0)}°`;
    const state = watching ? 'rec' : mo.on ? 'manual' : replay ? 'replay' : app.runMode === 'gait' ? 'gait' : 'hold';
    u.chip.textContent = { manual: 'you control it', gait: 'follows the gait', hold: 'holding', rec: 'recorded', replay: 'replays the recording' }[state];
    u.inp.disabled = watching;
    if (u.goBtn) u.goBtn.disabled = watching;
    u.chip.classList.toggle('manual', state === 'manual');
    u.card.classList.toggle('manual', state === 'manual');
    u.back.hidden = !(mo.on && motionOn);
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
    const key = `${app.runMode}:${anyManual ? 1 : 0}`;
    if (app.gaitStatusKey !== key) {
      app.gaitStatusKey = key;
      st.className = 'status' + (motionOn ? ' on' : '');
      if (watching) {
        st.innerHTML = '<span>Watching a recording: direct motor controls are paused.</span><button id="goGait">Open recording</button>';
      } else if (motionOn) {
        st.innerHTML = `<span>${replay ? 'Replaying recorded motor targets.' : 'The gait drives the motors.'} Drag any slider to take that motor over.</span>${anyManual ? '<button id="allBack">All back</button>' : ''}`;
      } else {
        st.innerHTML = '<span>No gait running: motors hold where you put them.</span><button id="goGait">Start gait</button>';
      }
      $('#allBack')?.addEventListener('click', () => r.manual.forEach(x => { x.on = false; }));
      $('#goGait')?.addEventListener('click', () => { ctx.selectTab('gait'); });
    }
  }
}
