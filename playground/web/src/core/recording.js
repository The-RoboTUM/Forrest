// Recorded motions (`playground/adapter/recordings.py` format): watch them exactly, replay their motor commands on
// the playground physics, or turn one recorded stride into an editable keyframe table.

import { NAMES, J } from './forrest.js';
import { gaitDefaults } from './gait.js';

export class Recording {
  constructor(json) {
    Object.assign(this, json);
    this.t0 = this.time[0];
    this.duration = this.time[this.time.length - 1] - this.t0;
  }

  /** index and fraction for time t (seconds since the start of the recording) */
  at(t) {
    const T = this.time, tt = this.t0 + Math.min(Math.max(t, 0), this.duration);
    let lo = 0, hi = T.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (T[m] <= tt) lo = m; else hi = m; }
    const f = T[hi] > T[lo] ? (tt - T[lo]) / (T[hi] - T[lo]) : 0;
    return [lo, hi, Math.min(1, Math.max(0, f))];
  }
  lerp(arr, t) { const [a, b, f] = this.at(t); return arr[a] + (arr[b] - arr[a]) * f; }
  hold(arr, t) { return arr[this.at(t)[0]]; } // zero-order hold, as the policy's 50 Hz commands
}

/** Put the recorded pose (and finite-difference joint speeds) into the sim at time t, without stepping. */
export function applyRecordedState(sim, rec, t) {
  const d = sim.d, h = 0.01;
  const t1 = Math.max(0, t - h), t2 = Math.min(rec.duration, t + h), dt = t2 - t1;
  const vel = arr => (dt > 1e-6 ? (rec.lerp(arr, t2) - rec.lerp(arr, t1)) / dt : 0);
  for (const [name, arr] of Object.entries(rec.joints)) {
    const j = sim.jid(name);
    if (j < 0) continue;
    d.qpos[sim.qadr(name)] = rec.lerp(arr, t);
    d.qvel[sim.dadr(name)] = vel(arr);
  }
  if (sim.mode !== 'hung') {
    d.qpos[sim.qadr('base_tx')] = rec.lerp(rec.base.x, t);
    d.qpos[sim.qadr('base_tz')] = sim.floorZ + rec.lerp(rec.base.z, t);
    d.qvel[sim.dadr('base_tx')] = vel(rec.base.x);
    d.qvel[sim.dadr('base_tz')] = vel(rec.base.z);
    if (sim.jid('base_ry') >= 0) {
      d.qpos[sim.qadr('base_ry')] = rec.lerp(rec.base.pitch, t);
      d.qvel[sim.dadr('base_ry')] = vel(rec.base.pitch);
    }
  }
  sim.mj.mj_forward(sim.m, d);
  sim.switchTendons();
  sim._contacts();
  sim.measure();
}

/** Motion source with the KeyframeGait interface that feeds the recorded motor targets to the motors. */
export class RecordingSource {
  constructor(sim, rec, { from = 0 } = {}) {
    this.sim = sim; this.rec = rec; this.from = from;
    this.G = { T: estimateStride(rec) || 1 };
    this.frozen = false; this.phase = 0; this.t_prev = 0;
  }
  launch() {
    // start from the recorded state at `from`, moving at its recorded speed
    applyRecordedState(this.sim, this.rec, this.from);
    this.start = this.sim.time;
  }
  targets(t) {
    const out = new Float64Array(8), tr = t - (this.start ?? 0) + this.from;
    NAMES.forEach((n, i) => { const a = this.rec.targets?.[n]; out[i] = a ? this.rec.hold(a, tr) : 0; });
    this.t_prev = t;
    return out;
  }
  contact() {}
  legPhase(leg) { return (((this.sim.time - (this.start ?? 0)) / this.G.T + 0.5 * leg) % 1 + 1) % 1; }
  snapshot() { return { kind: 'recording', start: this.start }; }
  restore(s) { if (s?.kind === 'recording') this.start = s.start; }
  update() {}
}

/** Median left-foot touchdown interval, from the recorded contact flags. */
export function estimateStride(rec) {
  const td = leftTouchdowns(rec);
  if (td.length < 3) return null;
  const iv = td.slice(1).map((t, i) => t - td[i]).sort((a, b) => a - b);
  return iv[Math.floor(iv.length / 2)];
}

function leftTouchdowns(rec) {
  if (!rec.contact) return [];
  const out = [];
  for (let i = 1; i < rec.contact.length; i++) if (rec.contact[i][0] && !rec.contact[i - 1][0]) out.push(rec.time[i] - rec.t0);
  return out;
}

/**
 * One recorded stride (left touchdown to the next, the last complete one after 2 s) as a hand-made gait table:
 * hip and winch targets sampled at `n` phases, touchdown placed at phase 0.2 like the gaits.py convention.
 */
export function strideToGait(rec, n = 14) {
  const td = leftTouchdowns(rec).filter(t => t > 2);
  if (td.length < 2 || !rec.targets) return null;
  const a = td[td.length - 2], b = td[td.length - 1], T = b - a;
  const key = name => {
    const ks = [];
    for (let i = 0; i < n; i++) {
      const ph = i / n, tt = a + (((ph - 0.2) % 1 + 1) % 1) * T;
      ks.push([+ph.toFixed(4), +rec.lerp(rec.targets[name], tt).toFixed(4)]);
    }
    return ks;
  };
  const vx = rec.vx ? rec.vx.slice(rec.at(a)[0], rec.at(b)[0] + 1).reduce((s, v, _, A) => s + v / A.length, 0) : 1.5;
  return {
    ...gaitDefaults(), T: +T.toFixed(3), T_start: +T.toFixed(3), hip_kd_scale: 1.0, smooth: 0.01, phase0: 0,
    hip: key(J.hip('l')), winch: key(J.winch('l')),
    launch: { vx: +vx.toFixed(2), phase0: 0.3, dz: 0.02 },
    source_note: `one stride (${T.toFixed(2)} s) of ${rec.title}, left leg; the right leg runs half a stride later`,
  };
}
