// Control loop: gait table + manual motor overrides + one-shot actions, at the run_kf.py rates
// (targets every CTRL_SUB = 5 physics steps = 100 Hz, contact reflexes every 2 ms step).

import { NAMES, SIDES, J, CONV } from './forrest.js';
import { KeyframeGait } from './gait.js';
import { Events } from './events.js';
import { History } from './history.js';

// targets every CONV.control_substeps physics steps (run_kf.CTRL_SUB), contact reflexes every step
export const ctrlSub = () => CONV.control_substeps;

export class Runner {
  constructor(sim, gait) {
    this.sim = sim;
    this.gaitOn = true;
    this.gaitDef = gait;
    // the motion source: a KeyframeGait by default, or anything with the same interface (RecordingSource)
    this.makeSource = () => new KeyframeGait(this.sim, this.gaitDef);
    this.gait = this.makeSource();
    // per legacy motor: manual override
    this.manual = NAMES.map(n => ({ name: n, on: false, target: 0, speed: 10, cmd: null }));
    this.actions = []; // { motor (index), target, speed, start, duration, release: 'back'|'hold', state }
    this.k = 0;
    this.events = new Events(sim);
    this.lastTargets = new Float64Array(8);
    this.commanded = new Float64Array(8);
    this.gaitTargets = new Float64Array(8);
    this.history = new History(sim);
  }

  _record() {
    this.history.push({ gait: this.gait.snapshot(), k: this.k, last: Float64Array.from(this.lastTargets),
      commanded: Float64Array.from(this.commanded), targets: Float64Array.from(this.sim.targets),
      sw: this.sim.groups.map(g => g.active) });
  }

  /** Continue the physics exactly from recorded step i (everything after it is discarded). */
  resumeAt(i) {
    const h = this.history, F = h.frame(i), x = F.extra, sim = this.sim;
    sim.restore({ qpos: F.qpos, qvel: F.qvel, act: new Float64Array(0), warm: F.warm, time: F.time, heat: F.hw.heat, targets: x.targets });
    // exactly as the live run had it after this step: tendon versions chosen from that step's wrap result
    // (one step behind, like WarpSim) and that step's foot forces
    sim.setSwitch(x.sw);
    sim.footF[0].set(F.footF.subarray(0, 3)); sim.footF[1].set(F.footF.subarray(3, 6));
    sim.footX[0] = F.footX[0]; sim.footX[1] = F.footX[1];
    sim.measure();
    this.gait.restore(x.gait);
    this.k = x.k;
    this.lastTargets.set(x.last); this.commanded.set(x.commanded);
    this.actions = [];
    for (const mo of this.manual) mo.cmd = null;
    h.truncate(i);
    const past = this.events.list.filter(e => e.t <= F.time + 1e-9); // keep what already happened
    this.events.reset();
    this.events.list = past;
    this.events.prime();
  }

  setGait(gait, { restart = false } = {}) {
    this.gaitDef = gait;
    this.makeSource = () => new KeyframeGait(this.sim, this.gaitDef);
    if (restart || !(this.gait instanceof KeyframeGait)) this.gait = this.makeSource();
    else this.gait.update(gait);
  }

  /** Use another motion source (e.g. RecordingSource) until setGait is called again. */
  setSource(factory) { this.makeSource = factory; this.gait = factory(); }

  reset({ launch = true } = {}) {
    this.sim.reset();
    this.gait = this.makeSource();
    if (launch && this.gaitOn) this.gait.launch();
    this.k = 0;
    this.actions = [];
    for (const mo of this.manual) mo.cmd = null;
    // without a gait the motors hold the start pose (not whatever the previous run last commanded)
    this.lastTargets.set(NAMES.map(n => this.sim.q(n)));
    this.commanded.set(this.lastTargets);
    this.sim.measure();
    this.events.reset();
    this.events.prime();
    this.history.clear();
    this._record();
  }

  _controlTick() {
    const sim = this.sim, t = sim.time;
    const g = this.gaitOn ? this.gait.targets(t) : this._holdTargets();
    this.gaitTargets.set(g);
    const dtc = sim.dt * ctrlSub();
    for (let i = 0; i < 8; i++) {
      let tgt = g[i];
      const mo = this.manual[i];
      if (mo.on) {
        if (mo.cmd == null) mo.cmd = sim.q(NAMES[i]);
        mo.cmd += clamp(mo.target - mo.cmd, -mo.speed * dtc, mo.speed * dtc);
        tgt = mo.cmd;
      } else mo.cmd = null;
      for (const a of this.actions) {
        if (a.motor !== i) continue;
        if (t < a.start) continue;
        if (a.state === 'wait') { a.state = 'go'; a.cmd = this.lastTargets[i]; a.from = a.cmd; }
        const end = a.start + a.duration;
        if (t <= end || a.release === 'hold') {
          a.cmd += clamp(a.target - a.cmd, -a.speed * dtc, a.speed * dtc);
          tgt = a.cmd;
        } else if (a.release === 'back') {
          // return to whatever the gait / manual wants, at the same speed
          a.cmd += clamp(tgt - a.cmd, -a.speed * dtc, a.speed * dtc);
          if (Math.abs(tgt - a.cmd) < 1e-3) a.state = 'done';
          else tgt = a.cmd;
        } else a.state = 'done';
      }
      this.commanded[i] = tgt;
    }
    this.actions = this.actions.filter(a => a.state !== 'done');
    this.lastTargets.set(this.commanded);
    NAMES.forEach((n, i) => { sim.targets[sim.hwIndex[n]] = this.commanded[i]; });
  }

  _holdTargets() {
    const out = new Float64Array(8);
    out.set(this.lastTargets);
    return out;
  }

  /** One 2 ms physics step (control tick every CTRL_SUB steps). */
  step() {
    if (this.k % ctrlSub() === 0) this._controlTick();
    this.sim.step();
    this.gait.contact([this.sim.footF[0][2], this.sim.footF[1][2]], this.sim.dt);
    this.k++;
    this.sim.measure();
    this.events.update(this.k);
    this._record();
  }

  addAction(a) { this.actions.push({ release: 'back', ...a, state: 'wait' }); }

  snapshot() {
    return { sim: this.sim.snapshot(), gait: this.gait.snapshot(), k: this.k, last: Float64Array.from(this.lastTargets) };
  }

  restore(s) {
    this.sim.restore(s.sim); this.gait.restore(s.gait); this.k = s.k; this.lastTargets.set(s.last);
    this.actions = [];
    this.events.reset();
    this.events.prime();
  }
}

const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
export { NAMES, SIDES, J };
