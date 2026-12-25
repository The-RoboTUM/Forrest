// Frame geometry for the views: joint anchors, tendon cable paths (with arcs over pulleys), pulleys,
// GST spring, per-joint "who is moving this joint" attribution. All in MuJoCo world coordinates (z up).

// Three colour meanings across the whole app: blue = driven by a motor (you control it),
// amber -> red = tension (cables, spring, joints pulled by them), grey = slack / passive.
export const PAL = {
  drive: '#5b8cff', driveDeep: '#2156d9', sat: '#ff3355', slack: '#7d848d', bone: '#d7dbe0',
  hypo: '#c2188f', viewport: '#2a2d31', floor: '#303439', grid: '#3b4046',
};
// Tendons are told apart by name, not colour; `role` is the one-line plain explanation.
export const TENDON_STYLE = {
  kft: { name: 'KFT', full: 'knee cable', role: 'wound by the winch motor; folds the knee and lifts the leg', scale: 1500 },
  gst: { name: 'GST', full: 'main spring tendon', role: 'runs from the hip spring to the toe; stores energy in stance', scale: 2500 },
  dft: { name: 'DFT', full: 'release tendon', role: 'charges in stance, then snaps the toe and releases the GST', scale: 1500 },
  edt1: { name: 'EDT-1', full: 'toe extensor 1', role: 'couples ankle extension to the toe', scale: 1500 },
  edt2: { name: 'EDT-2', full: 'toe extensor 2', role: 'couples ankle extension to the toe tip', scale: 1500 },
};
export const tendonStyle = t => TENDON_STYLE[t] || { name: t.toUpperCase(), full: t, role: 'passive cable', scale: 1500 };
export const OTHER_STYLE = {
  motor: { name: 'its motor' },
  ground: { name: 'ground / linkage' },
  gravity: { name: 'gravity / inertia' },
};

export const JOINT_LIST = [
  { key: 'hip', label: 'hip', motor: true },
  { key: 'winch', label: 'winch', motor: true },
  { key: 'knee', label: 'knee' },
  { key: 'ankle', label: 'ankle' },
  { key: 'pulley', label: 'spring pulley' },
  { key: 'mtp', label: 'toe base (j5)' },
  { key: 'toe', label: 'toe (j6)' },
];

/** Tension colour: slack grey, then yellow -> orange -> red with force / full scale. */
export function tensionColor(force, scale) {
  if (force <= 0.5) return [0.49, 0.52, 0.55];
  const x = Math.min(1, Math.sqrt(force / scale));
  const stops = [[1.0, 0.78, 0.22], [1.0, 0.46, 0.1], [0.9, 0.02, 0.2]];
  const s = x * 2, i = Math.min(1, Math.floor(s)), f = s - i;
  return stops[i].map((v, k) => v + (stops[i + 1][k] - v) * f);
}
export const rgbCss = c => `rgb(${c.map(v => Math.round(v * 255)).join(',')})`;

export class FrameGeom {
  constructor(sim) {
    this.sim = sim;
    const m = sim.m;
    this.pulleys = [];
    for (let g = 0; g < m.ngeom; g++) {
      const name = sim.idName('mjOBJ_GEOM', g) || '';
      if (m.geom_type[g] === sim.mj.mjtGeom.mjGEOM_CYLINDER.value && m.geom_contype[g] === 0 && m.geom_group[g] === 3)
        this.pulleys.push({ g, name, r: m.geom_size[3 * g], side: name[0] });
    }
    this.jointIds = {};
    for (const s of sim.sides) for (const k of Object.keys(sim.roles)) this.jointIds[`${s}_${k}`] = sim.jid(sim.roles[k](s));
    // dof -> per-tendon contribution needs the sparse tendon Jacobian; cache rows per logical tendon id lazily
  }

  anchor(s, key) {
    const j = this.jointIds[`${s}_${key}`], a = this.sim.d.xanchor;
    return [a[3 * j], a[3 * j + 1], a[3 * j + 2]];
  }

  axis(s, key) {
    const j = this.jointIds[`${s}_${key}`], a = this.sim.d.xaxis;
    return [a[3 * j], a[3 * j + 1], a[3 * j + 2]];
  }

  /** Cable path of MuJoCo tendon t as branches of points (split at pulley markers), arcs interpolated. */
  path(t) {
    const { m, d } = this.sim;
    const adr = d.ten_wrapadr[t], num = d.ten_wrapnum[t];
    const branches = [[]];
    let prev = null;
    for (let p = adr; p < adr + num; p++) {
      const obj = d.wrap_obj[p];
      if (obj === -2) { branches.push([]); prev = null; continue; }
      const pt = [d.wrap_xpos[3 * p], d.wrap_xpos[3 * p + 1], d.wrap_xpos[3 * p + 2]];
      const br = branches[branches.length - 1];
      if (prev && prev.obj >= 0 && obj === prev.obj) br.push(...arc(m, d, obj, prev.pt, pt));
      br.push(pt);
      prev = { obj, pt };
    }
    return branches.filter(b => b.length > 1);
  }

  /** Everything the 3D and 2D views draw for this frame. */
  frame() {
    const sim = this.sim, J = sim.roles;
    const out = { legs: {}, base: this.basePose() };
    for (const s of sim.sides) {
      const leg = { joints: {}, tendons: {}, pulleys: [], spring: null };
      for (const k of ['hip', 'winch', 'knee', 'kneeb', 'ankle', 'pulley', 'mtp', 'toe']) leg.joints[k] = { p: this.anchor(s, k), axis: this.axis(s, k), q: sim.q(J[k](s)) };
      for (const t of sim.tendons) {
        const T = sim.ten[`${s}_${t}`];
        const br = this.path(T.active);
        leg.tendons[t] = { branches: br, force: T.force, stretch: T.stretch, energy: T.energy, len: T.len };
      }
      const gst = leg.tendons.gst;
      if (gst?.branches.length && gst.branches[0].length > 1) {
        const a = gst.branches[0][0], b = gst.branches[0][1];
        const dir = norm(sub(a, b));
        leg.spring = { a, dir, stretch: Math.max(0, gst.stretch), force: gst.force, energy: gst.energy };
      }
      const tip = gst?.branches.length ? gst.branches[gst.branches.length - 1].at(-1) : leg.joints.toe.p;
      leg.toeTip = tip;
      leg.pulleys = this.pulleys.filter(p => p.side === s).map(p => {
        const g = p.g, x = sim.d.geom_xpos, R = sim.d.geom_xmat;
        return { name: p.name, r: p.r, c: [x[3 * g], x[3 * g + 1], x[3 * g + 2]], axis: [R[9 * g + 2], R[9 * g + 5], R[9 * g + 8]] };
      });
      leg.drivers = this.drivers(s);
      out.legs[s] = leg;
    }
    return out;
  }

  basePose() {
    const d = this.sim.d, b = this.sim.base;
    return { p: [d.xpos[3 * b], d.xpos[3 * b + 1], d.xpos[3 * b + 2]], q: [d.xquat[4 * b], d.xquat[4 * b + 1], d.xquat[4 * b + 2], d.xquat[4 * b + 3]] };
  }

  /**
   * Who moves each joint right now: generalized force on the joint's dof split into motor, each tendon
   * (J_t^T * spring tension), ground / linkage constraints (qfrc_constraint) and gravity / inertia (-qfrc_bias).
   */
  drivers(s) {
    const sim = this.sim, { m, d } = sim, J = sim.roles;
    const res = {};
    for (const { key, motor } of JOINT_LIST) {
      const jn = J[key](s), dof = sim.dadr(jn);
      const parts = {};
      if (motor) parts.motor = d.qfrc_applied[dof];
      for (const t of sim.tendons) {
        const T = sim.ten[`${s}_${t}`];
        let jt = 0;
        const adr = m.ten_J_rowadr[T.active], nnz = m.ten_J_rownnz[T.active];
        for (let k = adr; k < adr + nnz; k++) if (m.ten_J_colind[k] === dof) jt = d.ten_J[k];
        parts[t] = -jt * T.force; // tension pulls the tendon shorter
      }
      parts.ground = d.qfrc_constraint[dof];
      parts.gravity = -d.qfrc_bias[dof];
      let best = null, bestV = 0;
      for (const [k, v] of Object.entries(parts)) if (Math.abs(v) > bestV) { best = k; bestV = Math.abs(v); }
      res[key] = { parts, dominant: best, torque: bestV, vel: d.qvel[dof] };
    }
    return res;
  }
}

function arc(m, d, g, p1, p2) {
  const c = [d.geom_xpos[3 * g], d.geom_xpos[3 * g + 1], d.geom_xpos[3 * g + 2]];
  const R = d.geom_xmat;
  const a = [R[9 * g + 2], R[9 * g + 5], R[9 * g + 8]];
  const r1 = sub(p1, c), r2 = sub(p2, c);
  const h1 = dot(r1, a), h2 = dot(r2, a);
  const u1 = sub(r1, scale(a, h1)), u2 = sub(r2, scale(a, h2));
  const rad = Math.hypot(...u1);
  if (rad < 1e-6) return [];
  const u = scale(u1, 1 / rad), v = cross(a, u);
  const th = Math.atan2(dot(u2, v), dot(u2, u));
  const n = Math.max(2, Math.ceil(Math.abs(th) / 0.15));
  const pts = [];
  for (let i = 1; i < n; i++) {
    const f = i / n, ang = th * f, h = h1 + (h2 - h1) * f;
    pts.push(add(c, add(scale(a, h), add(scale(u, rad * Math.cos(ang)), scale(v, rad * Math.sin(ang))))));
  }
  return pts;
}

export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = a => { const l = Math.hypot(...a) || 1; return scale(a, 1 / l); };
