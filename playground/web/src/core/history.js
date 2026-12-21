// Every physics step (2 ms) of the live run, kept in a ring buffer: enough to draw any past moment exactly,
// to interpolate smoothly between two steps for slow motion, and to resume the physics from any step.
// Playback speed never changes the physics: the simulation always advances in the same fixed steps, and
// slow motion only changes how fast the display walks through them.

export class History {
  constructor(sim, seconds = 20) {
    this.sim = sim;
    const m = sim.m, hw = sim.hw;
    this.nq = m.nq; this.nv = m.nv; this.nm = hw.motors.length;
    this.cap = Math.ceil(seconds / sim.dt) + 1;
    // per step: time, qpos, qvel, qacc_warmstart, foot forces (6), foot centre x (2), support force,
    // motor torque / asked torque / envelope limit / heat (per motor), joint torque (per hw joint)
    this.nj = hw.joints.length;
    this.stride = 1 + this.nq + 2 * this.nv + 6 + 2 + 1 + 4 * this.nm + this.nj;
    this.buf = new Float64Array(this.cap * this.stride);
    this.extra = new Array(this.cap); // runner state (gait clock, last targets) for resuming
    this.clear();
  }

  clear() { this.start = 0; this.n = 0; }

  get first() { return this.n ? this.time(0) : 0; }
  get last() { return this.n ? this.time(this.n - 1) : 0; }
  _slot(i) { return (this.start + i) % this.cap; }
  time(i) { return this.buf[this._slot(i) * this.stride]; }

  push(extra) {
    const s = this.sim, d = s.d, hw = s.hw;
    let slot;
    if (this.n < this.cap) slot = this._slot(this.n++);
    else { slot = this.start; this.start = (this.start + 1) % this.cap; }
    let o = slot * this.stride;
    const b = this.buf;
    b[o++] = d.time;
    b.set(s.V('d', 'qpos'), o); o += this.nq;
    b.set(s.V('d', 'qvel'), o); o += this.nv;
    b.set(s.V('d', 'qacc_warmstart'), o); o += this.nv;
    b.set(s.footF[0], o); b.set(s.footF[1], o + 3); o += 6;
    b[o++] = s.footX[0]; b[o++] = s.footX[1];
    b[o++] = s.gantry.force;
    b.set(hw.tau, o); o += this.nm;
    b.set(hw.want, o); o += this.nm;
    b.set(hw.lim, o); o += this.nm;
    b.set(hw.heat, o); o += this.nm;
    b.set(hw.jtau, o);
    this.extra[slot] = extra;
  }

  /** index of the last step with time <= t (clamped) */
  index(t) {
    if (!this.n) return -1;
    let lo = 0, hi = this.n - 1;
    if (t <= this.time(0)) return 0;
    if (t >= this.time(hi)) return hi;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (this.time(m) <= t) lo = m; else hi = m; }
    return lo;
  }

  /** Raw views of step i. */
  frame(i) {
    const o = this._slot(i) * this.stride, b = this.buf;
    let p = o + 1;
    const take = n => { const v = b.subarray(p, p + n); p += n; return v; };
    const qpos = take(this.nq), qvel = take(this.nv), warm = take(this.nv), footF = take(6), footX = take(2), gantry = take(1)[0];
    const tau = take(this.nm), want = take(this.nm), lim = take(this.nm), heat = take(this.nm), jtau = take(this.nj);
    return { time: b[o], qpos, qvel, warm, footF, footX, gantry, hw: { tau, want, lim, heat, jtau }, extra: this.extra[this._slot(i)] };
  }

  /**
   * State at any time t inside the history, linearly interpolated between the two neighbouring steps
   * (joint angles, speeds, forces). Exact at step times; between them it is only used for display.
   */
  at(t) {
    if (!this.n) return null;
    const i = this.index(t);
    const A = this.frame(i);
    if (i >= this.n - 1 || t <= A.time) return A;
    const B = this.frame(i + 1);
    const dt = B.time - A.time;
    const f = dt > 1e-12 ? (t - A.time) / dt : 0;
    const mix = (a, b) => { const o = new Float64Array(a.length); for (let k = 0; k < a.length; k++) o[k] = a[k] + (b[k] - a[k]) * f; return o; };
    return {
      time: t, qpos: mix(A.qpos, B.qpos), qvel: mix(A.qvel, B.qvel), footF: mix(A.footF, B.footF), footX: mix(A.footX, B.footX),
      gantry: A.gantry + (B.gantry - A.gantry) * f,
      hw: { tau: mix(A.hw.tau, B.hw.tau), want: mix(A.hw.want, B.hw.want), lim: mix(A.hw.lim, B.hw.lim), heat: mix(A.hw.heat, B.hw.heat), jtau: mix(A.hw.jtau, B.hw.jtau) },
      extra: A.extra,
    };
  }

  /** Forget everything after step i (used when the physics resumes from step i). */
  truncate(i) { this.n = Math.min(this.n, i + 1); }
}
