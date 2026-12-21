// Forrest plant in MuJoCo WASM: the native-tendon MJCF plus JS ports of `forrest_mujoco`'s WarpSim kernels.
//
// Ported 1:1 from `mujoco/src/forrest_mujoco`:
//   * sim/warp_sim.py  switch_tendons kernel  -> switchTendons()   (A-D tendon versions, after each mj_step)
//   * sim/warp_sim.py  hw_motors kernel       -> motors()          (hardware_v1: PD -> datasheet envelope,
//                                                                    1:1 differential, heating), before mj_step
//   * WarpSim.__init__ model edits (profile gains, armature, friction, damping) come precomputed in robot.json
//     (written by adapter/build_bundle.py from a real WarpSim instance), applied here by name.
// Robot facts (joint roles, feet, spool, motor data, conventions) all come from bundle/robot.json via
// configureRobot(); this file holds none. Parity with WarpSim: web/tests/parity.mjs against bundle/reference/.
// Additions for the playground, all reported as assistance or HYPOTHETICAL by the UI:
//   * vertical gantry force on base_tz (fadeable), what-if tendon overrides, virtual tendon pulls.

// Filled once from robot.json by configureRobot() before anything else runs (see main.js / tests).
export const SIDES = [];        // leg 0 = left, leg 1 = right
export const J = {};            // role -> (side -> joint name), e.g. J.hip('l')
export const NAMES = [];        // gait motor order (adapter/gait_player.py NAMES)
export const TENDONS = [];      // logical tendons, display order
export const CONV = {};         // research conventions (control rate, gait defaults, fall criteria), with sources
const DISPLAY_ORDER = ['kft', 'gst', 'dft', 'edt1', 'edt2'];

/** Install the robot description (robot.json) for model `model`. */
export function configureRobot(robot, model) {
  const d = robot.models[model];
  SIDES.splice(0, SIDES.length, ...d.sides);
  for (const k of Object.keys(J)) delete J[k];
  for (const role of Object.keys(d.roles[SIDES[0]])) J[role] = s => d.roles[s][role];
  NAMES.splice(0, NAMES.length, ...robot.conventions.gait_motor_order);
  const t = d.tendons_logical;
  TENDONS.splice(0, TENDONS.length, ...DISPLAY_ORDER.filter(x => t.includes(x)), ...t.filter(x => !DISPLAY_ORDER.includes(x)));
  Object.assign(CONV, robot.conventions);
}

export class ForrestSim {
  /**
   * @param mj      loaded MuJoCo WASM module
   * @param opts    { xml: string, meshes: {file: Uint8Array}, plant: robot.json models[model], mode, model }
   */
  constructor(mj, { xml, meshes, plant, mode, model }) {
    this.mj = mj;
    this.plant = plant;
    this.mode = mode;
    this.modelName = model;
    const vfs = new mj.MjVFS();
    for (const [f, bytes] of Object.entries(meshes)) vfs.addBuffer('meshes/' + f, bytes);
    vfs.addBuffer('models/model.xml', new TextEncoder().encode(xml));
    this.m = mj.MjModel.from_xml_path('models/model.xml', vfs);
    vfs.delete();
    this.d = new mj.MjData(this.m);
    const m = this.m;
    this.nameId = (kind, name) => mj.mj_name2id(m, mj.mjtObj[kind].value, name);
    this.idName = (kind, id) => mj.mj_id2name(m, mj.mjtObj[kind].value, id);
    this.jid = n => this.nameId('mjOBJ_JOINT', n);
    this.qadr = n => m.jnt_qposadr[this.jid(n)];
    this.dadr = n => m.jnt_dofadr[this.jid(n)];
    this.dt = m.opt.timestep;
    this._views = new Map();
    this._applyPlant();
    this._initHw();
    this._initSwitch();
    this._initTendons();
    this._initContacts();
    this.gantry = { on: mode !== 'hung', fade: 1.0, z: null, k: 20000, c: 1800, force: 0 };
    this.overrides = {}; // `${side}_${tendon}` -> { restDelta (m), kScale, pull (N) }
    this.targets = new Float64Array(this.hw.joints.length); // per hw joint, rad
    this.reset();
  }

  /** Cached typed-array view of an MjModel/MjData field (each embind property access allocates a new view;
   *  a cached view is refreshed if WASM memory growth detached its buffer). */
  V(which, key) {
    // cached per MjData object, because the display path temporarily swaps in a second MjData (withView)
    const obj = which === 'm' ? this.m : this.d;
    let c = this._views.get(obj);
    if (!c) { c = new Map(); this._views.set(obj, c); }
    let v = c.get(key);
    if (!v || v.buffer.byteLength === 0) { v = obj[key]; c.set(key, v); }
    return v;
  }

  /**
   * Draw a recorded state without touching the live physics: fills a second MjData with the state, runs
   * fn() with sim.d pointing at it, then restores the live data and the live tendon switch / measurements.
   * `frame` = { qpos, qvel, time, footF, footX, hw: {jtau, want, lim, heat}, gantry } (see core/history.js).
   */
  withView(frame, fn) {
    const live = this.d, mj = this.mj;
    if (!this.dv) this.dv = new mj.MjData(this.m);
    const dv = this.dv;
    dv.qpos.set(frame.qpos); dv.qvel.set(frame.qvel); dv.time = frame.time;
    mj.mj_forward(this.m, dv);
    const keep = {
      footF: this.footF.map(a => Float64Array.from(a)), footX: [...this.footX], gantry: this.gantry.force,
      heat: Float64Array.from(this.hw.heat), jtau: Float64Array.from(this.hw.jtau),
      want: Float64Array.from(this.hw.want), lim: Float64Array.from(this.hw.lim),
    };
    this.d = dv;
    try {
      this.footF[0].set(frame.footF.subarray(0, 3)); this.footF[1].set(frame.footF.subarray(3, 6));
      this.footX[0] = frame.footX[0]; this.footX[1] = frame.footX[1];
      this.gantry.force = frame.gantry;
      this.hw.jtau.set(frame.hw.jtau); this.hw.want.set(frame.hw.want); this.hw.lim.set(frame.hw.lim); this.hw.heat.set(frame.hw.heat);
      this.switchTendons();
      this.measure();
      fn();
    } finally {
      this.d = live;
      this.footF[0].set(keep.footF[0]); this.footF[1].set(keep.footF[1]);
      this.footX[0] = keep.footX[0]; this.footX[1] = keep.footX[1]; this.gantry.force = keep.gantry;
      this.hw.heat.set(keep.heat); // heat feeds the motor model: never leave a displayed value in the physics
      this.hw.jtau.set(keep.jtau); this.hw.want.set(keep.want); this.hw.lim.set(keep.lim);
      this.switchTendons(); // the switch writes the shared model: put the live selection back
      this.measure();
    }
  }

  // ------------------------------------------------------------------ model setup
  _applyPlant() {
    const { m, plant: P } = this;
    const NG = m.actuator_gainprm.length / m.nu, NB = m.actuator_biasprm.length / m.nu;
    for (const [name, a] of Object.entries(P.actuators)) {
      const i = this.nameId('mjOBJ_ACTUATOR', name);
      if (i < 0) continue;
      m.actuator_gainprm[i * NG] = a.gainprm0;
      for (let k = 0; k < 3; k++) m.actuator_biasprm[i * NB + k] = a.biasprm[k];
      m.actuator_forcelimited[i] = a.forcelimited;
      m.actuator_forcerange[2 * i] = a.forcerange[0];
      m.actuator_forcerange[2 * i + 1] = a.forcerange[1];
    }
    for (const [name, v] of Object.entries(P.dofs)) {
      const j = this.jid(name);
      if (j < 0) continue;
      const d = m.jnt_dofadr[j];
      m.dof_armature[d] = v.armature;
      m.dof_frictionloss[d] = v.frictionloss;
      m.dof_damping[d] = v.damping;
    }
    for (const [name, t] of Object.entries(P.tendons)) {
      const i = this.nameId('mjOBJ_TENDON', name);
      if (i < 0) continue;
      m.tendon_stiffness[i] = t.stiffness;
      m.tendon_damping[i] = t.damping;
      m.tendon_lengthspring[2 * i] = t.springlength[0];
      m.tendon_lengthspring[2 * i + 1] = t.springlength[1];
    }
    this.baseSpring = Float64Array.from(m.tendon_lengthspring);
    this.baseStiff = Float64Array.from(m.tendon_stiffness);
  }

  _initHw() {
    const { m, plant: P } = this;
    const hw = P.hw;
    this.hw = {
      joints: hw.joints,
      jprm: hw.jprm,
      units: hw.units,
      motors: hw.motors.map(t => ({ ...t, s: t.curve.map(c => c[0]), tq: t.curve.map(c => c[1]) })),
      qa: [], da: [],
      kpScale: new Float64Array(hw.joints.length).fill(1),
      kdScale: new Float64Array(hw.joints.length).fill(1),
      strength: new Float64Array(hw.motors.length).fill(1),
      heat: new Float64Array(hw.motors.length),
      tau: new Float64Array(hw.motors.length), // motor torque after envelope
      want: new Float64Array(hw.motors.length), // motor torque the PD asked for
      lim: new Float64Array(hw.motors.length), // envelope limit at the current speed
      speed: new Float64Array(hw.motors.length),
      jtau: new Float64Array(hw.joints.length), // joint torque applied
    };
    for (const jn of hw.joints) {
      const j = this.jid(jn);
      this.hw.qa.push(m.jnt_qposadr[j]);
      this.hw.da.push(m.jnt_dofadr[j]);
    }
    this.hwIndex = Object.fromEntries(hw.joints.map((n, i) => [n, i]));
  }

  _initSwitch() {
    this.groups = this.plant.switch.map(g => ({
      name: g.name,
      side: g.name[0],
      tendon: g.name.slice(2),
      ids: g.tendons.map(n => this.nameId('mjOBJ_TENDON', n)),
      c5: this.nameId('mjOBJ_GEOM', g.pulleys[0]),
      c6: this.nameId('mjOBJ_GEOM', g.pulleys[1]),
      kNom: g.k, bNom: g.b, k: g.k, b: g.b,
      active: -1, state: 0,
    }));
    this.groupOf = Object.fromEntries(this.groups.map(g => [g.name, g]));
  }

  _initTendons() {
    // Logical tendons (what a person calls "the left GST"), resolved to the active MuJoCo version each step.
    this.ten = {};
    for (const s of SIDES) for (const t of TENDONS) {
      const key = `${s}_${t}`;
      const id = this.nameId('mjOBJ_TENDON', key);
      this.ten[key] = { key, side: s, tendon: t, id, group: this.groupOf[key] || null, force: 0, stretch: 0, len: 0, energy: 0, active: id };
    }
  }

  _initContacts() {
    const g = n => this.nameId('mjOBJ_GEOM', n);
    this.floor = g(this.plant.floor_geom);
    this.legOf = new Int32Array(this.m.ngeom).fill(-1);
    SIDES.forEach((s, leg) => { for (const geom of this.plant.feet[s]) this.legOf[g(geom)] = leg; });
    this.base = this.nameId('mjOBJ_BODY', this.plant.base_body);
    this.floorZ = this.plant.floor_z;
    this.cf = new this.mj.DoubleBuffer(6);
    this.footF = [new Float64Array(3), new Float64Array(3)];
    this.footX = [NaN, NaN];
  }

  // ------------------------------------------------------------------ state
  reset({ height = 0, vx = 0 } = {}) {
    const { m, d, mj, plant: P } = this;
    mj.mj_resetData(m, d);
    for (let j = 0; j < m.njnt; j++) {
      const n = this.idName('mjOBJ_JOINT', j);
      const a = m.jnt_qposadr[j];
      if (n === 'base_tx' || n === 'base_ry') d.qpos[a] = 0;
      else if (n === 'base_tz') d.qpos[a] = P.base_z0 + height;
      else if (n in P.init_qpos) d.qpos[a] = P.init_qpos[n];
    }
    if (this.mode !== 'hung') d.qvel[this.dadr('base_tx')] = vx;
    // neutral targets = start pose, pantograph target 0; restore nominal PD gain scales so stale gait kdScale never leaks
    this.hw.joints.forEach((jn, i) => { this.targets[i] = d.qpos[this.hw.qa[i]]; });
    for (let i = 0; i < m.nu; i++) d.ctrl[i] = 0;
    this.hw.kpScale.fill(1); this.hw.kdScale.fill(1);
    this.hw.heat.fill(0); this.hw.tau.fill(0); this.hw.want.fill(0); this.hw.lim.fill(0); this.hw.jtau.fill(0);
    if (this.gantry && this.gantry.z == null) this.gantry.z = P.base_z0;
    this.hit = null;
    mj.mj_forward(m, d);
    this.switchTendons();
    this._contacts();
    this.measure();
  }

  /** Moves a joint and keeps the KFT spool equality and j4 pulley lock satisfied (start_pose helpers). */
  setJoint(name, value) {
    const { m, d } = this;
    d.qpos[this.qadr(name)] = value;
    for (const s of SIDES) {
      if (name === J.winch(s)) this.syncSpool(s);
    }
    this.applyPulleyLock();
  }

  /** KFT spool slide follows the winch through the model's joint equality (slide = c0 + c1 * winch). */
  syncSpool(s) {
    const sp = this.plant.spool[s];
    this.d.qpos[this.qadr(sp.slide)] = sp.c0 + sp.c1 * this.d.qpos[this.qadr(sp.winch)];
  }

  // ------------------------------------------------------------------ derived robot facts (from robot.json)
  get weight() { return this.plant.mass * Math.hypot(...this.plant.gravity); }
  get spoolRadius() { return this.plant.spool[SIDES[0]].radius; }
  _unitOf(joint) { const i = this.hwIndex[joint]; return this.hw.units.find(u => u[1] === i || u[2] === i); }
  /** Largest torque the motor(s) can put on this joint (a differential pair: both motors together). */
  jointPeak(joint) { const u = this._unitOf(joint); return u[0] === 0 ? this.hw.motors[u[3]].peak : this.hw.motors[u[3]].peak + this.hw.motors[u[4]].peak; }
  /** Live joint torque applied to this motor joint, N·m. */
  jointTorque(joint) { return this.hw.jtau[this.hwIndex[joint]]; }
  /** Current speed-dependent torque limit on this joint (differential pair: sum of both motors' limits), N·m. */
  jointLimit(joint) { const u = this._unitOf(joint); return u[0] === 0 ? this.hw.lim[u[3]] : this.hw.lim[u[3]] + this.hw.lim[u[4]]; }
  /** True when any motor driving this joint is asking above its live torque-speed/thermal envelope. */
  jointSaturated(joint) {
    const u = this._unitOf(joint);
    const ids = u[0] === 0 ? [u[3]] : [u[3], u[4]];
    return ids.some(mi => mi >= 0 && Math.abs(this.hw.want[mi]) > this.hw.lim[mi] + 1);
  }
  /** Speed at which the motor envelope reaches zero torque (no-load speed), rad/s. */
  noLoadSpeed(joint) { const u = this._unitOf(joint), c = this.hw.motors[u[3]].curve; return c[c.length - 1][0]; }

  applyPulleyLock() {
    // apply_pulley_lock: r4p = (target - sum(coef*q)) / coef0 for the fixed tendon *_gst_pulley_lock
    const { m, d } = this;
    for (const s of SIDES) {
      const t = this.nameId('mjOBJ_TENDON', `${s}_gst_pulley_lock`);
      if (t < 0) continue;
      const adr = m.tendon_adr[t], num = m.tendon_num[t];
      let eq = -1;
      for (let e = 0; e < m.neq; e++) if (m.eq_type[e] === this.mj.mjtEq.mjEQ_TENDON.value && m.eq_obj1id[e] === t) eq = e;
      if (eq < 0) continue;
      const NE = m.eq_data.length / m.neq;
      const target = m.tendon_length0[t] + m.eq_data[eq * NE];
      let rest = 0;
      for (let k = 1; k < num; k++) rest += m.wrap_prm[adr + k] * d.qpos[m.jnt_qposadr[m.wrap_objid[adr + k]]];
      d.qpos[m.jnt_qposadr[m.wrap_objid[adr]]] = (target - rest) / m.wrap_prm[adr];
    }
  }

  restore(s) {
    const { d, m, mj } = this;
    d.qpos.set(s.qpos); d.qvel.set(s.qvel);
    if (s.act?.length) d.act.set(s.act);
    d.qacc_warmstart.set(s.warm); d.time = s.time;
    this.hw.heat.set(s.heat); this.targets.set(s.targets);
    this.hit = null;
    mj.mj_forward(m, d);
    this.switchTendons();
    this._contacts();
    this.measure();
  }

  // ------------------------------------------------------------------ hardware_v1 motors (hw_motors kernel)
  _envelope(mt, speed) {
    const s = Math.abs(speed);
    let out = 0;
    if (s <= mt.s[0]) out = mt.tq[0];
    for (let i = 0; i < mt.s.length - 1; i++) {
      const a = mt.s[i], b = mt.s[i + 1];
      if (s > a && s <= b) out = mt.tq[i] + (mt.tq[i + 1] - mt.tq[i]) * (s - a) / (b - a);
    }
    return out;
  }

  _motor(mi, tau, speed) {
    const hw = this.hw, mt = hw.motors[mi];
    const peak = mt.peak, cont = mt.cont;
    const hn = Math.sqrt(Math.max(hw.heat[mi], 0)) / cont;
    let avail = peak;
    if (hn > 1) avail = peak + (cont - peak) * Math.min((hn - 1) / 0.1, 1);
    const scale = hw.strength[mi] * avail / peak;
    let lim = peak * scale;
    // The envelope limits motoring only; braking may use the full available torque.
    if (tau * speed > 0) lim = this._envelope(mt, speed) * scale;
    hw.want[mi] = tau; hw.lim[mi] = lim; hw.speed[mi] = speed;
    return Math.min(Math.max(tau, -lim), lim);
  }

  motors() {
    const { hw } = this;
    const d = { qpos: this.V('d', 'qpos'), qvel: this.V('d', 'qvel'), qfrc_applied: this.V('d', 'qfrc_applied') };
    const dt = this.dt;
    const pd = j => {
      const p = hw.jprm[j];
      const tgt = Math.min(Math.max(this.targets[j], p.lo), p.hi);
      return hw.kpScale[j] * p.kp * (tgt - d.qpos[hw.qa[j]]) - hw.kdScale[j] * p.kd * d.qvel[hw.da[j]];
    };
    for (const [kind, ja, jb, m1, m2] of hw.units) {
      const qa = d.qvel[hw.da[ja]];
      const ta = pd(ja);
      if (kind === 0) {
        const t1 = this._motor(m1, ta, qa);
        d.qfrc_applied[hw.da[ja]] += t1;
        hw.jtau[ja] = t1; hw.tau[m1] = t1;
        hw.heat[m1] += dt / hw.motors[m1].tau_th * (t1 * t1 - hw.heat[m1]);
      } else {
        const qb = d.qvel[hw.da[jb]];
        const tb = pd(jb);
        // 1:1 differential: motor speeds qa +- qb, motor torques (ta +- tb) / 2.
        const t1 = this._motor(m1, 0.5 * (ta + tb), qa + qb);
        const t2 = this._motor(m1 + 1, 0.5 * (ta - tb), qa - qb);
        d.qfrc_applied[hw.da[ja]] += t1 + t2;
        d.qfrc_applied[hw.da[jb]] += t1 - t2;
        hw.jtau[ja] = t1 + t2; hw.jtau[jb] = t1 - t2;
        hw.tau[m1] = t1; hw.tau[m2] = t2;
        hw.heat[m1] += dt / hw.motors[m1].tau_th * (t1 * t1 - hw.heat[m1]);
        hw.heat[m2] += dt / hw.motors[m2].tau_th * (t2 * t2 - hw.heat[m2]);
      }
    }
  }

  // ------------------------------------------------------------------ tendon switch (switch_tendons kernel)
  _touches(t, geom) {
    const adr = this.V('d', 'ten_wrapadr')[t], num = this.V('d', 'ten_wrapnum')[t], obj = this.V('d', 'wrap_obj');
    for (let p = adr; p < adr + num; p++) if (obj[p] === geom) return true;
    return false;
  }

  switchTendons() {
    const len = this.V('d', 'ten_length'), stiff = this.V('m', 'tendon_stiffness'), damp = this.V('m', 'tendon_damping');
    const m = { tendon_stiffness: stiff, tendon_damping: damp }, d = { ten_length: len };
    for (const g of this.groups) {
      const [tw, t5, t6] = g.ids;
      let active = tw, st = 0;
      if (!(this._touches(tw, g.c5) && this._touches(tw, g.c6))) {
        if (d.ten_length[t5] >= d.ten_length[t6]) { active = t5; st = this._touches(t5, g.c5) ? 3 : 2; }
        else { active = t6; st = this._touches(t6, g.c6) ? 1 : 2; }
      }
      for (const t of g.ids) {
        m.tendon_stiffness[t] = t === active ? g.k : 0;
        m.tendon_damping[t] = t === active ? g.b : 0;
      }
      g.active = active; g.state = st;
    }
  }

  /** Set the active version of each switched tendon directly (used when resuming from a recorded step). */
  setSwitch(actives) {
    const stiff = this.V('m', 'tendon_stiffness'), damp = this.V('m', 'tendon_damping');
    this.groups.forEach((g, i) => {
      g.active = actives[i];
      for (const t of g.ids) { stiff[t] = t === g.active ? g.k : 0; damp[t] = t === g.active ? g.b : 0; }
    });
  }

  // ------------------------------------------------------------------ what-if overrides (HYPOTHETICAL)
  setOverride(key, ov) {
    if (!ov || (!ov.restDelta && (ov.kScale ?? 1) === 1 && !ov.pull)) delete this.overrides[key];
    else this.overrides[key] = { restDelta: 0, kScale: 1, pull: 0, ...ov };
    this._applyOverrides();
  }

  get hypothetical() { return Object.keys(this.overrides).length > 0; }

  _applyOverrides() {
    const m = this.m;
    m.tendon_lengthspring.set(this.baseSpring);
    for (let i = 0; i < m.ntendon; i++) { if (!this.isSwitched(i)) { m.tendon_stiffness[i] = this.baseStiff[i]; } }
    for (const g of this.groups) g.k = g.kNom;
    for (const [key, ov] of Object.entries(this.overrides)) {
      const T = this.ten[key];
      if (!T) continue;
      const ids = T.group ? T.group.ids : [T.id];
      for (const i of ids) {
        const lo = this.baseSpring[2 * i], hi = this.baseSpring[2 * i + 1];
        m.tendon_lengthspring[2 * i + 1] = hi + ov.restDelta;
        // dead band "0 L0": keep the lower end
        m.tendon_lengthspring[2 * i] = lo === hi ? hi + ov.restDelta : lo;
      }
      if (T.group) T.group.k = T.group.kNom * ov.kScale;
      else m.tendon_stiffness[T.id] = this.baseStiff[T.id] * ov.kScale;
    }
    this.switchTendons();
  }

  isSwitched(i) { return this.groups.some(g => g.ids.includes(i)); }

  _virtualPulls() {
    const { m, d } = this;
    for (const [key, ov] of Object.entries(this.overrides)) {
      if (!ov.pull) continue;
      const T = this.ten[key];
      const t = T.group ? T.group.active : T.id;
      // tension `pull` shortens the tendon: qfrc += J^T * (-pull)  (sparse ten_J)
      const adr = m.ten_J_rowadr[t], nnz = m.ten_J_rownnz[t];
      for (let k = adr; k < adr + nnz; k++) d.qfrc_applied[m.ten_J_colind[k]] -= d.ten_J[k] * ov.pull;
    }
  }

  // ------------------------------------------------------------------ stepping
  step() {
    const { m, d, mj } = this;
    this.V('d', 'qfrc_applied').fill(0);
    this.motors();
    if (this.mode !== 'hung' && this.gantry.on && this.gantry.fade > 0) {
      const z = d.qpos[this.qadr('base_tz')], vz = d.qvel[this.dadr('base_tz')];
      const f = Math.max(0, this.gantry.k * (this.gantry.z - z) - this.gantry.c * vz) * this.gantry.fade;
      this.gantry.force = f;
      d.qfrc_applied[this.dadr('base_tz')] += f;
    } else this.gantry.force = 0;
    this._virtualPulls();
    mj.mj_step(m, d);
    // The switch takes effect next substep, like WarpSim.
    this.switchTendons();
    this._contacts();
  }

  _contacts() {
    const { m, d, mj } = this;
    this.footF[0].fill(0); this.footF[1].fill(0);
    const wx = [0, 0];
    const n = d.ncon;
    if (n) {
      const cons = d.contact;
      for (let c = 0; c < n; c++) {
        const con = cons.get(c);
        const g1 = con.geom1, g2 = con.geom2;
        if (g1 !== this.floor && g2 !== this.floor) { con.delete(); continue; }
        mj.mj_contactForce(m, d, c, this.cf);
        const f = this.cf.GetView(), fr = con.frame, pos = con.pos;
        const fw = [0, 1, 2].map(k => f[0] * fr[k] + f[1] * fr[3 + k] + f[2] * fr[6 + k]);
        const sign = g1 === this.floor ? 1 : -1; // force ON the non-floor geom
        const other = g1 === this.floor ? g2 : g1;
        const leg = this.legOf[other];
        if (leg >= 0) {
          for (let k = 0; k < 3; k++) this.footF[leg][k] += sign * fw[k];
          wx[leg] += Math.max(sign * fw[2], 0) * pos[0];
        } else if (!this.hit && Math.abs(fw[2]) > CONV.fall.nonfoot_contact_N) {
          this.hit = { time: d.time, geom: this.idName('mjOBJ_GEOM', other), force: Math.abs(fw[2]) };
        }
        con.delete();
      }
      cons.delete();
    }
    for (let leg = 0; leg < 2; leg++) {
      const fz = Math.max(this.footF[leg][2], 0);
      this.footX[leg] = fz > 1e-6 ? wx[leg] / fz : NaN;
    }
  }

  // ------------------------------------------------------------------ measurements for display
  measure() {
    const m = { tendon_stiffness: this.V('m', 'tendon_stiffness'), tendon_lengthspring: this.V('m', 'tendon_lengthspring') };
    const d = { ten_length: this.V('d', 'ten_length') };
    for (const T of Object.values(this.ten)) {
      const t = T.group ? T.group.active : T.id;
      const k = T.group ? T.group.k : m.tendon_stiffness[T.id];
      const L = d.ten_length[t], L0 = m.tendon_lengthspring[2 * t + 1];
      T.active = t;
      T.len = L;
      T.stretch = L - L0;
      T.force = k * Math.max(0, L - L0); // tension, N (spring part)
      T.energy = 0.5 * k * Math.max(0, L - L0) ** 2;
      T.k = k;
    }
  }

  get height() { return this.d.xpos[3 * this.base + 2] - this.floorZ; }
  get x() { return this.d.xpos[3 * this.base]; }
  get vx() { return this.mode === 'hung' ? 0 : this.d.qvel[this.dadr('base_tx')]; }
  get time() { return this.d.time; }

  /** Fall = the research convention (CONV.fall, from run_kf.py): non-foot floor contact, low base, torso pitch. */
  collapsed() {
    if (this.mode === 'hung') return null;
    if (this.hit) return `non-foot contact: ${this.hit.geom} (${this.hit.force.toFixed(0)} N)`;
    const F = CONV.fall;
    if (this.height < F.min_base_height_m) return `base height ${this.height.toFixed(2)} m < ${F.min_base_height_m} m`;
    if (this.mode === 'pitch' && Math.abs(this.q('base_ry')) > F.max_pitch_rad) return `torso pitch ${(this.q('base_ry') * 57.3).toFixed(0)}° (> ${(F.max_pitch_rad * 57.3).toFixed(0)}°)`;
    for (let i = 0; i < this.m.nq; i++) if (!Number.isFinite(this.d.qpos[i])) return 'non-finite state';
    return null;
  }

  q(name) { return this.V('d', 'qpos')[this._qa(name)]; }
  qd(name) { return this.V('d', 'qvel')[this._da(name)]; }
  _qa(name) { let a = this._qaCache?.[name]; if (a === undefined) { (this._qaCache ||= {})[name] = a = this.qadr(name); } return a; }
  _da(name) { let a = this._daCache?.[name]; if (a === undefined) { (this._daCache ||= {})[name] = a = this.dadr(name); } return a; }

  dispose() { this.cf.delete(); this.dv?.delete(); this.d.delete(); this.m.delete(); }
}
