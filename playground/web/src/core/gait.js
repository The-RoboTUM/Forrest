// Keyframe gait player, a 1:1 port of experiments/hwv1_motion_prior/keyframes.py (KeyframeGait) plus the
// `launch` initial condition of run_kf.py, so a table played here is the table played on WarpSim.
//
// A gait is the same plain object as in gaits.py:
//   { T, T_start, t_hold, ramp_cycles, hip_kd_scale, smooth, phase0, stand: {hip, winch},
//     hip: [[phase, rad], ...], winch: [[phase, rad], ...], launch?, gate?, sync?, raibert? }
// Left leg uses phase, right leg phase + 0.5. Hip roll / lateral targets are 0.

import { J, SIDES, CONV } from './forrest.js';

// keyframes.N (samples per stride) and gaits.BASE (defaults of every table) come from robot.json conventions
const samples = () => CONV.gait_curve_samples;

/** Dense periodic curve (N samples over phase 0..1) and its phase derivative (keyframes.curve). */
export function curve(keys, smooth = 0.025) {
  const N = samples();
  const p = keys.map(k => k[0]), v = keys.map(k => k[1]);
  const xp = [...p.map(x => x - 1), ...p, ...p.map(x => x + 1)];
  const fp = [...v, ...v, ...v];
  const lin = new Float64Array(N);
  for (let i = 0; i < N; i++) lin[i] = interp(i / N, xp, fp);
  let out = lin;
  if (smooth > 0) {
    // circular convolution with a normalised Gaussian (numpy: ifft(fft(lin) * fft(k)))
    const k = new Float64Array(N);
    let sum = 0;
    for (let i = 0; i < N; i++) { const g = Math.min(i / N, 1 - i / N); k[i] = Math.exp(-0.5 * (g / smooth) ** 2); sum += k[i]; }
    const nz = [];
    for (let i = 0; i < N; i++) if (k[i] / sum > 1e-15) nz.push(i);
    out = new Float64Array(N);
    for (let n = 0; n < N; n++) {
      let acc = 0;
      for (const j of nz) acc += lin[(n - j + N) % N] * k[j];
      out[n] = acc / sum;
    }
  }
  const d = new Float64Array(N);
  for (let i = 0; i < N; i++) d[i] = (out[(i + 1) % N] - out[(i - 1 + N) % N]) * N / 2;
  return [out, d];
}

function interp(x, xp, fp) {
  // numpy.interp with sorted xp (keyframe phases are sorted in gaits.py)
  if (x <= xp[0]) return fp[0];
  if (x >= xp[xp.length - 1]) return fp[fp.length - 1];
  let lo = 0, hi = xp.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xp[mid] <= x) lo = mid; else hi = mid; }
  const a = xp[lo], b = xp[hi];
  return b === a ? fp[hi] : fp[lo] + (fp[hi] - fp[lo]) * (x - a) / (b - a);
}

export function sample(c, phase) {
  const N = c[0].length;
  const i = ((Math.floor((((phase % 1) + 1) % 1) * N)) % N + N) % N;
  return [c[0][i], c[1][i]];
}

/** Defaults every gaits.py table builds on (gaits.BASE), read from robot.json. */
export const gaitDefaults = () => structuredClone(CONV.gait_defaults);

export class KeyframeGait {
  constructor(sim, gait) {
    this.sim = sim;
    this.G = { ...gaitDefaults(), ...gait };
    this.phase = 0; this.t_prev = 0; this.launched = false; this.frozen = false;
    this.loaded = [false, false]; this.count = [0, 0]; this.resets = 0; this.waits = 0;
    this.rebuild();
    this.applyKd();
  }

  rebuild() {
    const sm = this.G.smooth ?? 0.025;
    this.c_hip = curve(this.G.hip, sm);
    this.c_winch = curve(this.G.winch, sm);
    const hi = this.sim.hwIndex[J.hip('l')];
    this.kp_hip = this.sim.hw.jprm[hi].kp;
    this.kd_hip = this.sim.hw.jprm[hi].kd * (this.G.hip_kd_scale ?? 1);
  }

  applyKd() {
    for (const s of SIDES) this.sim.hw.kdScale[this.sim.hwIndex[J.hip(s)]] = this.G.hip_kd_scale ?? 1;
    this.kd_hip = this.sim.hw.jprm[this.sim.hwIndex[J.hip('l')]].kd * (this.G.hip_kd_scale ?? 1);
  }

  /** Live edit: replaces the tables/params without restarting the clock. */
  update(gait) {
    this.G = { ...gaitDefaults(), ...gait };
    this.rebuild();
    this.applyKd();
  }

  legPhase(leg) { return ((this.phase + (this.G.phase0_offset ?? 0) + 0.5 * leg) % 1 + 1) % 1; }

  period(t) {
    const G = this.G;
    if (this.launched || G.ramp_cycles <= 0) return G.T;
    if (t < G.t_hold) return G.T_start;
    const denom = G.ramp_cycles * 0.5 * (G.T_start + G.T);
    const k = denom > 0 ? Math.min(1, (t - G.t_hold) / denom) : 1;
    return G.T_start + k * (G.T - G.T_start);
  }

  blend(t) {
    const G = this.G;
    if (this.launched || G.ramp_cycles <= 0) return 1;
    if (t < G.t_hold) return 0;
    const denom = G.ramp_cycles * 0.5 * (G.T_start + G.T);
    const x = denom > 0 ? Math.min(1, (t - G.t_hold) / denom) : 1;
    return x * x * (3 - 2 * x);
  }

  /** run_kf.launch: running start. Call after sim.reset(). */
  launch() {
    const L = this.G.launch;
    if (!L) return;
    const sim = this.sim, d = sim.d;
    this.phase = L.phase0; this.launched = true;
    if (L.set_pose ?? true) {
      SIDES.forEach((s, leg) => {
        const ph = L.phase0 + 0.5 * leg;
        d.qpos[sim.qadr(J.hip(s))] = sample(this.c_hip, ph)[0];
        const w = sample(this.c_winch, ph)[0];
        d.qpos[sim.qadr(J.winch(s))] = w;
        sim.syncSpool(s);
      });
    }
    if (sim.mode !== 'hung') {
      d.qpos[sim.qadr('base_tz')] += L.dz ?? 0;
      d.qvel[sim.dadr('base_tx')] = L.vx;
    }
    sim.mj.mj_forward(sim.m, d);
    sim.switchTendons();
    sim._contacts();
  }

  /** Called every physics step with vertical foot forces (keyframes.contact / gate_contact). */
  contact(fz, dt) {
    const G = this.G;
    if (G.gate) return this._gate(fz, dt);
    const S = G.sync;
    for (let leg = 0; leg < 2; leg++) {
      const want = this.loaded[leg] ? fz[leg] > 4 : fz[leg] >= 10;
      this.count[leg] = want !== this.loaded[leg] ? this.count[leg] + 1 : 0;
      if (this.count[leg] * dt >= 0.01 - 1e-9) {
        this.loaded[leg] = want; this.count[leg] = 0;
        if (want && S && (this.launched || this.blend(this.t_prev) >= 1)) {
          const ph = ((this.phase + (G.phase0_offset ?? 0) + 0.5 * leg) % 1 + 1) % 1;
          if (S.window[0] <= ph && ph <= S.window[1]) { this.phase += S.td_phase - ph; this.resets++; }
        }
      }
    }
  }

  _gate(fz, dt) {
    const Gt = this.G.gate, on = Gt.fz, off = 0.3 * Gt.fz;
    this.frozen = false;
    const ready = () => this.launched || this.blend(this.t_prev) >= 1;
    const dist = leg => ((this.legPhase(leg) - Gt.td + 0.5) % 1 + 1) % 1 - 0.5;
    for (let leg = 0; leg < 2; leg++) {
      const want = this.loaded[leg] ? fz[leg] > off : fz[leg] >= on;
      this.count[leg] = want !== this.loaded[leg] ? this.count[leg] + 1 : 0;
      if (this.count[leg] * dt >= 0.01 - 1e-9) {
        this.loaded[leg] = want; this.count[leg] = 0;
        if (want && ready()) {
          const dd = dist(leg);
          if (Gt.accept[0] <= dd && dd <= Gt.accept[1]) { this.phase -= dd; this.resets++; }
        }
      }
    }
    if (ready()) for (let leg = 0; leg < 2; leg++) {
      const dd = dist(leg);
      if (-Gt.hold <= dd && dd < 0 && !this.loaded[leg]) { this.frozen = true; this.waits++; }
    }
  }

  /** Targets for the 8 legacy-order motors (l0 l1 l2 l8 r0 r1 r2 r8) at time t. */
  targets(t) {
    const G = this.G;
    const T = this.period(t);
    if ((t >= G.t_hold || this.launched) && !this.frozen) this.phase += (t - this.t_prev) / T;
    this.t_prev = t;
    const b = this.blend(t);
    const out = new Float64Array(8), ff = new Float64Array(8);
    const HIP = [2, 6], WINCH = [3, 7];
    for (let leg = 0; leg < 2; leg++) {
      const ph = this.phase + (G.phase0 ?? 0) + 0.5 * leg;
      let [hip, dhip] = sample(this.c_hip, ph);
      const [win] = sample(this.c_winch, ph);
      const R = G.raibert;
      if (R && b >= 1) {
        const lp = ((ph % 1) + 1) % 1;
        const wgt = lp >= 0.5 ? clamp((lp - 0.70) / 0.10, 0, 1) : clamp((0.35 - lp) / 0.15, 0, 1);
        hip += wgt * clamp(R.k * (this.sim.vx - R.v0), -0.35, 0.35);
      }
      out[HIP[leg]] = G.stand.hip + b * (hip - G.stand.hip);
      out[WINCH[leg]] = G.stand.winch + b * (win - G.stand.winch);
      ff[HIP[leg]] = b * dhip / T;
    }
    for (const i of HIP) out[i] += this.kd_hip / this.kp_hip * ff[i];
    return out;
  }

  snapshot() { return { kind: 'keyframe', phase: this.phase, t_prev: this.t_prev, launched: this.launched, frozen: this.frozen, loaded: [...this.loaded], count: [...this.count] }; }
  restore(s) {
    if (!s || s.kind !== 'keyframe' || !Array.isArray(s.loaded) || !Array.isArray(s.count)) return;
    Object.assign(this, { phase: s.phase, t_prev: s.t_prev, launched: s.launched, frozen: s.frozen, loaded: [...s.loaded], count: [...s.count] });
  }
}

const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
