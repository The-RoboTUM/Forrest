// Discrete gait events detected from the simulated state each physics step: touchdown / lift-off,
// GST clutch engage / release, DFT release, toe snap, KFT taut / slack, motor saturation.
// Thresholds are display choices, written next to each detector.

import { J, SIDES } from './forrest.js';

// headline = shown as a big flash + toast; the rest are small rings and log entries.
export const EVENT_STYLE = {
  touchdown: { label: 'foot lands', color: '#9aa3ad' },
  liftoff: { label: 'foot lifts off', color: '#9aa3ad' },
  gst_engage: { label: 'spring tendon engages', color: '#ffc838' },
  gst_release: { label: 'spring tendon releases', color: '#ffc838' },
  dft_release: { label: 'release tendon snaps', color: '#ff7a1a', headline: true },
  toe_snap: { label: 'toe snaps', color: '#ff3d6e', headline: true },
  kft_taut: { label: 'knee cable starts pulling', color: '#5b8cff' },
  kft_slack: { label: 'knee cable goes slack', color: '#5b8cff' },
  saturation: { label: 'motor at its limit', color: '#ff3355' },
};

export class Events {
  constructor(sim) {
    this.sim = sim;
    this.reset();
  }

  reset() {
    this.quietUntil = null;
    this.list = [];
    this.fresh = [];
    const leg = () => ({ loaded: false, count: 0, gst: false, dft: false, dftPeak: 0, kft: false, snap: false, snapPeak: 0, snapPos: null, snapT: null });
    this.st = [leg(), leg()];
    this.satCount = new Map();
    this.satLastT = new Map();
  }

  /** Start the detectors from the current state so a reset doesn't report phantom transitions. */
  prime() {
    const sim = this.sim;
    if (this.quietUntil == null || sim.time < this.quietUntil - 0.06) this.quietUntil = sim.time + 0.05; // settle after a reset
    SIDES.forEach((s, leg) => {
      const S = this.st[leg];
      S.loaded = sim.footF[leg][2] >= 10;
      S.gst = (sim.ten[`${s}_gst`]?.force ?? 0) > 30;
      S.dft = (sim.ten[`${s}_dft`]?.force ?? 0) > 60;
      S.dftPeak = S.dft ? (sim.ten[`${s}_dft`]?.force ?? 0) : 0;
      S.kft = (sim.ten[`${s}_kft`]?.force ?? 0) > 20;
      const w6 = sim.qd(J.toe(s));
      S.snap = w6 > 15;
      S.snapPeak = S.snap ? w6 : 0;
      S.snapPos = S.snap ? this.anchor(J.toe(s)) : null;
      S.snapT = S.snap ? sim.time : null;
    });
  }

  _push(e) {
    this.list.push(e);
    this.fresh.push(e);
    if (this.list.length > 400) this.list.shift();
  }

  _emit(type, side, pos, value, extra = '') {
    this._push({
      t: this.sim.time, type, side, pos, value,
      text: `${side === 'l' ? 'Left' : side === 'r' ? 'Right' : ''} ${EVENT_STYLE[type].label}${extra}`,
    });
  }

  anchor(jname) {
    const j = (this.jc ||= {})[jname] ??= this.sim.jid(jname), a = this.sim.V('d', 'xanchor');
    return [a[3 * j], a[3 * j + 1], a[3 * j + 2]];
  }

  update() {
    const sim = this.sim, dt = sim.dt;
    if (sim.time < (this.quietUntil ?? 0)) { this.prime(); return; }
    SIDES.forEach((s, leg) => {
      const S = this.st[leg];
      // touchdown / lift-off: 10 N on, 4 N off, 10 ms debounce
      const fz = sim.footF[leg][2];
      const want = S.loaded ? fz > 4 : fz >= 10;
      S.count = want !== S.loaded ? S.count + 1 : 0;
      if (S.count * dt >= 0.01 - 1e-9) {
        S.loaded = want; S.count = 0;
        const p = this.anchor(J.toe(s));
        this._emit(want ? 'touchdown' : 'liftoff', s, [Number.isFinite(sim.footX[leg]) ? sim.footX[leg] : p[0], p[1], sim.floorZ], fz);
      }
      // GST clutch: carries > 30 N = engaged, < 3 N = released
      const gst = sim.ten[`${s}_gst`]?.force ?? 0;
      if (!S.gst && gst > 30) { S.gst = true; this._emit('gst_engage', s, this.anchor(J.pulley(s)), gst); }
      else if (S.gst && gst < 3) { S.gst = false; this._emit('gst_release', s, this.anchor(J.pulley(s)), gst); }
      // DFT: charged above 60 N, released when it drops below 3 N (reports the peak it held)
      const dft = sim.ten[`${s}_dft`]?.force ?? 0;
      if (dft > 60) { S.dft = true; S.dftPeak = Math.max(S.dftPeak, dft); }
      else if (S.dft && dft < 3) {
        this._emit('dft_release', s, this.anchor(J.mtp(s)), S.dftPeak, ` (held ${S.dftPeak.toFixed(0)} N)`);
        S.dft = false; S.dftPeak = 0;
      }
      // toe snap: j6 flexing faster than 15 rad/s (re-armed below 5 rad/s); reports the peak speed
      const w6 = sim.qd(J.toe(s));
      if (!S.snap && w6 > 15) { S.snap = true; S.snapPeak = w6; S.snapPos = this.anchor(J.toe(s)); S.snapT = sim.time; }
      else if (S.snap) {
        S.snapPeak = Math.max(S.snapPeak, w6);
        if (w6 < 5) {
          S.snap = false;
          if (S.snapT != null && S.snapPos != null) {
            this._push({
              t: S.snapT, type: 'toe_snap', side: s, pos: S.snapPos, value: S.snapPeak,
              text: `${s === 'l' ? 'Left' : 'Right'} toe snaps (${S.snapPeak.toFixed(0)} rad/s)`,
            });
          }
          S.snapT = null; S.snapPos = null;
        }
      }
      // KFT: winch actually pulling (> 20 N) / slack (< 2 N)
      const kft = sim.ten[`${s}_kft`]?.force ?? 0;
      if (!S.kft && kft > 20) { S.kft = true; this._emit('kft_taut', s, this.anchor(J.knee(s)), kft); }
      else if (S.kft && kft < 2) { S.kft = false; this._emit('kft_slack', s, this.anchor(J.knee(s)), kft); }
    });
    // motor saturation: asked torque above the envelope by > 1 N m for 20 ms (throttled to 1 per 0.5 s per motor)
    const hw = sim.hw;
    for (let i = 0; i < hw.motors.length; i++) {
      const over = Math.abs(hw.want[i]) > hw.lim[i] + 1;
      const c = over ? (this.satCount.get(i) || 0) + 1 : 0;
      this.satCount.set(i, c);
      if (c * dt >= 0.02 && c * dt < 0.02 + dt / 2) {
        const last = this.satLastT.get(i) ?? -1;
        if (sim.time - last > 0.5) {
          this.satLastT.set(i, sim.time);
          const unit = hw.units.find(u => u[3] === i || u[4] === i);
          if (!unit) continue;
          const jn = hw.joints[unit[1]];
          this._emit('saturation', jn[0], this.anchor(jn), hw.lim[i], `: ${hw.motors[i].name} (${motorLabel(jn, unit, i)})`);
        }
      }
    }
  }

  take() { const f = this.fresh; this.fresh = []; return f; }
}

function motorLabel(jn, unit, i) {
  if (unit[0] === 0) return SIDES.some(s => J.winch(s) === jn) ? 'winch' : 'hip roll';
  return i === unit[3] ? 'diff. motor A' : 'diff. motor B';
}
