// 3D view. Colour has three meanings: blue = motor (driven), amber -> red = tension, grey = slack / passive.
// Labels come in three levels: off, key (only what is loaded right now) and all; anything under the
// mouse is always labelled, so detail appears where you look. World = MuJoCo frame (z up).

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Line2 } from 'three/examples/jsm/lines/Line2.js';
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
import { LineGeometry } from 'three/examples/jsm/lines/LineGeometry.js';
import { SIDES, TENDONS, J as ROLE } from '../core/forrest.js';
import { TENDON_STYLE, OTHER_STYLE, JOINT_LIST, PAL, tensionColor, rgbCss, add, scale, norm, cross, sub } from './geom.js';

const SIDE_NAME = { l: 'Left', r: 'Right' };
const FONT = '"IBM Plex Sans", system-ui, sans-serif';

export class Scene3D {
  constructor(el) {
    this.el = el;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(PAL.viewport);
    el.appendChild(this.renderer.domElement);
    this.labelCanvas = document.createElement('canvas');
    Object.assign(this.labelCanvas.style, { position: 'absolute', inset: '0', pointerEvents: 'none' });
    el.appendChild(this.labelCanvas);
    this.labelList = [];
    this.mouse = null;
    this.renderer.domElement.addEventListener('pointermove', e => { const r = el.getBoundingClientRect(); this.mouse = [e.clientX - r.left, e.clientY - r.top]; });
    this.renderer.domElement.addEventListener('pointerleave', () => { this.mouse = null; });
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(38, 1, 0.02, 100);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(0.35, -3.3, -0.2);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0, -0.55);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x303030, 1.5));
    const sun = new THREE.DirectionalLight(0xffffff, 1.5);
    sun.position.set(2, -3, 4);
    this.scene.add(sun);
    this.lineMats = [];
    this.opts = { cad: 'ghost', schematic: true, labels: 'key', follow: true };
    this.flashes = [];
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
  }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    const dpr = Math.min(window.devicePixelRatio, 2);
    this.labelCanvas.width = w * dpr; this.labelCanvas.height = h * dpr;
    this.labelCanvas.style.width = w + 'px'; this.labelCanvas.style.height = h + 'px';
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    for (const m of this.lineMats) m.resolution.set(w, h);
  }

  /** Side-on camera that frames the robot. */
  frontView() {
    const x = this.sim ? this.sim.x : 0, hung = this.sim?.mode === 'hung';
    this.camera.position.set(x + 0.3, -3.1, hung ? -0.15 : -0.25);
    this.controls.target.set(x + 0.12, 0, hung ? -0.5 : -0.6);
  }

  lineMat(color, width, dashed = false) {
    const m = new LineMaterial({ color, linewidth: width, dashed, dashSize: 0.012, gapSize: 0.01, transparent: true });
    m.resolution.set(this.el.clientWidth, this.el.clientHeight);
    this.lineMats.push(m);
    return m;
  }

  line(color, width, dashed) {
    const g = new LineGeometry();
    g.setPositions([0, 0, 0, 0, 0, 0]);
    const l = new Line2(g, this.lineMat(color, width, dashed));
    l.frustumCulled = false;
    l.renderOrder = 5;
    this.root.add(l);
    return l;
  }

  setLine(l, pts) {
    if (!pts || pts.length < 2) { l.visible = false; return; }
    l.visible = true;
    const flat = new Float32Array(pts.length * 3);
    pts.forEach((p, i) => flat.set(p, 3 * i));
    if (l.userData.n !== pts.length) { l.geometry.dispose(); l.geometry = new LineGeometry(); l.userData.n = pts.length; }
    l.geometry.setPositions(flat);
    if (l.material.dashed) l.computeLineDistances();
  }

  /**
   * A label drawn on the 2D overlay. `show`: 'always' | 'key' | 'all' | 'hover' decides at which label level it
   * appears; a hovered label always appears. `kind`: 'tag' (small) | 'flash' (event).
   */
  label(kind = 'tag', show = 'key') {
    const o = { kind, show, on: true, text: '', color: '#fff', strong: false, opacity: 1, position: new THREE.Vector3() };
    this.labelList.push(o);
    return o;
  }

  _drawLabels() {
    const cv = this.labelCanvas, ctx = cv.getContext('2d');
    const dpr = cv.width / (cv.clientWidth || 1);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = cv.clientWidth, H = cv.clientHeight;
    ctx.clearRect(0, 0, W, H);
    const lvl = this.opts.labels, v = new THREE.Vector3();
    const items = [];
    let hover = null, hd = 22;
    for (const o of this.labelList) {
      if (!o.on || !o.text) continue;
      v.copy(o.position).project(this.camera);
      if (v.z > 1 || Math.abs(v.x) > 1.1 || Math.abs(v.y) > 1.1) continue;
      const x = (v.x + 1) / 2 * W, y = (1 - v.y) / 2 * H;
      const it = { o, x, y };
      if (this.mouse && o.show !== 'always' && o.kind === 'tag') {
        const d = Math.hypot(x - this.mouse[0], y - this.mouse[1]);
        if (d < hd) { hd = d; hover = it; }
      }
      const visible = o.kind === 'flash' || o.show === 'always' || (lvl === 'all' && o.show !== 'hover') || (lvl === 'key' && o.show === 'key');
      if (visible) items.push(it);
    }
    if (hover && !items.includes(hover)) items.push(hover);
    if (hover) hover.hover = true;
    const pri = it => (it.hover ? 4 : it.o.kind === 'flash' ? 3 : it.o.strong ? 2 : 1);
    items.sort((a, b) => pri(b) - pri(a));
    const placed = [];
    for (const it of items) {
      const o = it.o, flash = o.kind === 'flash';
      ctx.font = `${flash ? 600 : o.strong || it.hover ? 600 : 500} ${flash ? 13 : 11.5}px ${FONT}`;
      const w = ctx.measureText(o.text).width + (flash ? 14 : 12), h = flash ? 22 : 18;
      const x = Math.round(it.x - (flash ? w / 2 : -8)), y = Math.round(it.y - h / 2);
      if (!it.hover && placed.some(r => x < r[0] + r[2] && x + w > r[0] && y < r[1] + r[3] && y + h > r[1])) continue;
      placed.push([x, y, w, h]);
      ctx.globalAlpha = o.opacity * (o.strong || flash || it.hover ? 1 : 0.8);
      ctx.fillStyle = flash ? o.color : 'rgba(22,24,27,0.82)';
      ctx.fillRect(x, y, w, h);
      if (!flash) { ctx.fillStyle = o.color; ctx.fillRect(x, y, 3, h); }
      ctx.fillStyle = flash ? '#16181b' : '#f2f4f6';
      ctx.fillText(o.text, x + (flash ? 7 : 8), y + h - (flash ? 6.5 : 5.5));
    }
    ctx.globalAlpha = 1;
  }

  build(sim, geom, visual) {
    if (this.root) {
      this.scene.remove(this.root);
      const mats = new Set();
      this.root.traverse(o => {
        o.geometry?.dispose?.();
        if (Array.isArray(o.material)) o.material.forEach(m => m && mats.add(m));
        else if (o.material) mats.add(o.material);
      });
      if (this.cadMats) { mats.add(this.cadMats.solid); mats.add(this.cadMats.ghost); }
      mats.forEach(m => m.dispose?.());
    }
    this.lineMats = [];
    this.labelList = [];
    this.flashes = [];
    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.sim = sim; this.geom = geom;
    this._ground(sim);
    this._cad(sim, visual);
    this.links = {}; this.tlines = {}; this.tlabels = {}; this.springs = {}; this.markers = {}; this.pulleyMeshes = { l: [], r: [] };
    for (const s of SIDES) {
      this.links[s] = [this.line(PAL.bone, 5), this.line(PAL.bone, 3), this.line(PAL.drive, 3)];
      this.tlines[s] = {};
      this.tlabels[s] = {};
      for (const t of TENDONS) {
        this.tlines[s][t] = [0, 1].map(() => ({ solid: this.line(0xffffff, 3), dash: this.line(0x7d848d, 1.5, true) }));
        this.tlabels[s][t] = this.label('tag', 'key');
      }
      this.springs[s] = { coil: this.line(0xffffff, 3), label: this.label('tag', 'key') };
      this.markers[s] = {};
      for (const j of JOINT_LIST) {
        const r0 = j.motor ? 0.03 : 0.02;
        const grp = new THREE.Group();
        const disc = new THREE.Mesh(new THREE.CircleGeometry(r0, 32), new THREE.MeshBasicMaterial({ color: PAL.drive, transparent: true, opacity: 0.8, side: THREE.DoubleSide, depthTest: false }));
        const ring = new THREE.Mesh(new THREE.RingGeometry(r0 + 0.004, r0 + 0.011, 40), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, side: THREE.DoubleSide, depthTest: false }));
        const tick = new THREE.Mesh(new THREE.PlaneGeometry(0.005, r0 + 0.006), new THREE.MeshBasicMaterial({ color: 0x16181b, side: THREE.DoubleSide, depthTest: false }));
        tick.position.y = (r0 + 0.006) / 2;
        const spin = new THREE.Group(); spin.add(tick);
        disc.renderOrder = ring.renderOrder = 10; tick.renderOrder = 11;
        grp.add(disc, ring, spin);
        this.root.add(grp);
        this.markers[s][j.key] = { grp, disc, ring, spin, def: j, label: this.label('tag', j.motor ? 'key' : 'hover') };
      }
    }
    this.pulleyGroup = new THREE.Group();
    this.root.add(this.pulleyGroup);
    for (const p of geom.pulleys) {
      const m = new THREE.Mesh(new THREE.TorusGeometry(p.r, 0.0022, 6, 40), new THREE.MeshBasicMaterial({ color: 0xaab1b9, transparent: true, opacity: 0.8 }));
      this.pulleyGroup.add(m);
      this.pulleyMeshes[p.side].push({ mesh: m, g: p.g });
    }
    this.torso = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.42, 0.16), new THREE.MeshBasicMaterial({ color: 0x9aa1a9, wireframe: true, transparent: true, opacity: 0.4 }));
    this.root.add(this.torso);
    this.gantry = { rope: this.line(0xaab1b9, 2, true), label: this.label('tag', 'key') };
    this.applyOpts();
    this.frontView();
  }

  _ground(sim) {
    const z = sim.floorZ, size = 200;
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(size, 6), new THREE.MeshStandardMaterial({ color: PAL.floor, roughness: 1 }));
    plane.position.set(size / 2 - 10, 0, z - 0.001);
    this.root.add(plane);
    const pts = [];
    for (let x = -10; x <= size - 10; x += 0.5) pts.push(x, -3, z, x, 3, z);
    for (let y = -3; y <= 3; y += 0.5) pts.push(-10, y, z, size - 10, y, z);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    this.root.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: PAL.grid })));
    for (let x = 0; x <= 60; x += 1) {
      const tick = new THREE.Mesh(new THREE.PlaneGeometry(0.015, 0.5), new THREE.MeshBasicMaterial({ color: 0x8a9199 }));
      tick.position.set(x, 0, z + 0.0005);
      this.root.add(tick);
      const o = this.label('tag', 'always');
      o.text = `${x} m`; o.color = '#8a9199'; o.opacity = 0.75;
      o.position.set(x, -0.42, z);
    }
  }

  _cad(sim, visual) {
    this.cad = [];
    const solid = new THREE.MeshStandardMaterial({ color: 0xc4c9ce, metalness: 0.2, roughness: 0.65 });
    const ghost = new THREE.MeshStandardMaterial({ color: 0xc9ced4, transparent: true, opacity: 0.12, depthWrite: false, roughness: 1 });
    this.cadMats = { solid, ghost };
    if (!visual) return;
    const geoCache = {};
    const geoms = visual.json.geoms_by_model?.[sim.modelName] || visual.json.geoms;
    for (const gspec of geoms) {
      const mi = visual.json.meshes[gspec.mesh];
      if (!geoCache[gspec.mesh]) {
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(visual.bin, mi.offset, mi.nv * 3), 3));
        g.setIndex(new THREE.BufferAttribute(new Uint32Array(visual.bin, mi.offset + mi.nv * 12, mi.nt * 3), 1));
        g.computeVertexNormals();
        geoCache[gspec.mesh] = g;
      }
      const body = sim.nameId('mjOBJ_BODY', gspec.body);
      if (body < 0) continue;
      const mesh = new THREE.Mesh(geoCache[gspec.mesh], ghost);
      mesh.position.set(...gspec.pos);
      const q = gspec.quat; mesh.quaternion.set(q[1], q[2], q[3], q[0]);
      const holder = new THREE.Group();
      holder.add(mesh);
      this.root.add(holder);
      this.cad.push({ holder, mesh, body });
    }
  }

  applyOpts() {
    const { cad, schematic } = this.opts;
    for (const c of this.cad || []) { c.holder.visible = cad !== 'off'; c.mesh.material = cad === 'solid' ? this.cadMats.solid : this.cadMats.ghost; }
    for (const s of SIDES) for (const l of this.links?.[s] || []) l.visible = schematic;
    if (this.pulleyGroup) this.pulleyGroup.visible = schematic;
    if (this.torso) this.torso.visible = cad === 'off';
  }

  update(sim, F) {
    const d = sim.d;
    for (const c of this.cad) {
      const b = c.body;
      c.holder.position.set(d.xpos[3 * b], d.xpos[3 * b + 1], d.xpos[3 * b + 2]);
      c.holder.quaternion.set(d.xquat[4 * b + 1], d.xquat[4 * b + 2], d.xquat[4 * b + 3], d.xquat[4 * b]);
    }
    const bp = F.base;
    this.torso.position.set(...bp.p);
    this.torso.quaternion.set(bp.q[1], bp.q[2], bp.q[3], bp.q[0]);
    const R = d.geom_xmat, gx = d.geom_xpos, m4 = new THREE.Matrix4();
    for (const { mesh, g } of [...this.pulleyMeshes.l, ...this.pulleyMeshes.r]) {
      mesh.position.set(gx[3 * g], gx[3 * g + 1], gx[3 * g + 2]);
      m4.set(R[9 * g], R[9 * g + 1], R[9 * g + 2], 0, R[9 * g + 3], R[9 * g + 4], R[9 * g + 5], 0, R[9 * g + 6], R[9 * g + 7], R[9 * g + 8], 0, 0, 0, 0, 1);
      mesh.quaternion.setFromRotationMatrix(m4);
    }
    for (const s of SIDES) this._leg(sim, s, F.legs[s]);
    // support rope
    const g = sim.gantry;
    if (sim.mode !== 'hung' && g.on && g.fade > 0) {
      this.setLine(this.gantry.rope, [bp.p, [bp.p[0], bp.p[1], bp.p[2] + 1.2]]);
      this.gantry.label.on = true;
      this.gantry.label.position.set(bp.p[0], bp.p[1], bp.p[2] + 0.42);
      this.gantry.label.color = '#aab1b9';
      this.gantry.label.text = `support carries ${g.force.toFixed(0)} N`;
    } else { this.gantry.rope.visible = false; this.gantry.label.on = false; }
    if (this.opts.follow) {
      const dx = bp.p[0] - this.controls.target.x;
      this.controls.target.x += dx; this.camera.position.x += dx;
    }
    this._flashes();
  }

  _leg(sim, s, L) {
    const j = L.joints, side = SIDE_NAME[s];
    this.setLine(this.links[s][0], [j.hip.p, j.knee.p, j.ankle.p, j.mtp.p, j.toe.p, L.toeTip]);
    this.setLine(this.links[s][1], [j.knee.p, j.kneeb.p]);
    this.setLine(this.links[s][2], [j.hip.p, j.winch.p]);
    for (const t of TENDONS) {
      const T = L.tendons[t], st = TENDON_STYLE[t], slack = T.force <= 0.5;
      T.branches.forEach((br, bi) => {
        if (bi > 1) return;
        const pair = this.tlines[s][t][bi];
        const f = t === 'gst' && bi === 1 ? 2 * T.force : T.force; // 2:1 compound pulley: lower cable carries 2x
        this.setLine(slack ? pair.dash : pair.solid, br);
        (slack ? pair.solid : pair.dash).visible = false;
        if (!slack) { pair.solid.material.color.setRGB(...tensionColor(f, st.scale)); pair.solid.material.linewidth = 2.5 + 6 * Math.min(1, Math.sqrt(f / st.scale)); }
      });
      for (let bi = T.branches.length; bi < 2; bi++) { this.tlines[s][t][bi].solid.visible = false; this.tlines[s][t][bi].dash.visible = false; }
      const lab = this.tlabels[s][t];
      const br = T.branches[t === 'gst' ? T.branches.length - 1 : 0];
      lab.on = !!br;
      if (br) {
        lab.position.set(...midpoint(br));
        const f = t === 'gst' ? 2 * T.force : T.force;
        const loaded = f > 0.06 * st.scale;
        lab.show = loaded ? 'key' : 'all';
        lab.strong = loaded;
        lab.color = slack ? PAL.slack : rgbCss(tensionColor(f, st.scale));
        lab.text = slack ? `${side} ${st.name} slack` : `${side} ${st.name} ${f.toFixed(0)} N`;
      }
    }
    const sp = L.spring, coil = this.springs[s];
    if (sp) {
      const len = Math.max(0.03, 0.13 - 1.2 * sp.stretch);
      this.setLine(coil.coil, helix(sp.a, sp.dir, len, 0.016, 9));
      coil.coil.material.color.setRGB(...tensionColor(sp.force, TENDON_STYLE.gst.scale));
      coil.coil.material.linewidth = sp.force > 0.5 ? 4 : 2;
      coil.label.on = true;
      coil.label.position.set(...add(sp.a, scale(sp.dir, len + 0.03)));
      coil.label.color = rgbCss(tensionColor(sp.force, TENDON_STYLE.gst.scale));
      coil.label.show = sp.force > 100 ? 'key' : 'all';
      coil.label.strong = sp.force > 100;
      coil.label.text = sp.force > 0.5 ? `${side} spring ${sp.energy.toFixed(1)} J stored` : `${side} spring relaxed`;
    } else { coil.coil.visible = false; coil.label.on = false; }
    for (const jd of JOINT_LIST) {
      const mk = this.markers[s][jd.key], J = j[jd.key], dr = L.drivers[jd.key];
      mk.grp.position.set(...J.p);
      mk.grp.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(...J.axis).normalize());
      mk.spin.rotation.z = (jd.key === 'winch' ? -1 : 1) * J.q;
      mk.label.position.set(...J.p);
      if (jd.motor) {
        const jname = ROLE[jd.key](s);
        const tq = sim.jointTorque(jname);
        const sat = sim.jointSaturated(jname);
        const x = Math.min(1, Math.abs(tq) / sim.jointPeak(jname));
        const col = sat ? PAL.sat : PAL.drive;
        mk.disc.material.color.set(col); mk.ring.material.color.set(col);
        mk.disc.material.opacity = 0.35 + 0.65 * x;
        mk.grp.scale.setScalar(1 + 0.5 * x);
        mk.label.color = col;
        mk.label.strong = sat || x > 0.3;
        mk.label.show = sat || x > 0.3 ? 'key' : 'all';
        mk.label.text = `${side} ${jd.label} motor ${Math.abs(tq).toFixed(0)} N·m${sat ? ' · at its limit' : ''}`;
      } else {
        const src = dr.dominant, tendon = !!TENDON_STYLE[src];
        const x = Math.min(1, dr.torque / 60);
        const col = tendon ? rgbCss(tensionColor(dr.torque * 25, TENDON_STYLE[src].scale)) : '#aab1b9';
        mk.disc.material.color.set(col); mk.ring.material.color.set(tendon ? col : '#c8cdd2');
        mk.disc.material.opacity = 0.2 + 0.6 * x;
        mk.grp.scale.setScalar(0.85 + 0.6 * x);
        const who = tendon ? `${TENDON_STYLE[src].name} (${TENDON_STYLE[src].full})` : (OTHER_STYLE[src] || { name: src }).name;
        mk.label.color = col;
        mk.label.text = `${side} ${jd.label}: moved by ${who}, ${dr.torque.toFixed(0)} N·m`;
      }
    }
  }

  flash(e, style) {
    const col = new THREE.Color(style.color);
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.02, 0.028, 40), new THREE.MeshBasicMaterial({ color: col, transparent: true, side: THREE.DoubleSide, depthTest: false }));
    ring.position.set(...e.pos);
    ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, -1, 0));
    ring.renderOrder = 20;
    this.root.add(ring);
    let lab = null;
    if (style.headline) {
      lab = this.label('flash', 'always');
      lab.text = e.text.trim(); lab.color = style.color;
      lab.position.set(e.pos[0], e.pos[1] - 0.05, e.pos[2] + 0.09);
    }
    this.flashes.push({ ring, lab, t0: performance.now(), big: !!style.headline });
  }

  _flashes() {
    const now = performance.now(), reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.flashes = this.flashes.filter(f => {
      const a = (now - f.t0) / (f.big ? 1500 : 700);
      if (a >= 1) {
        this.root.remove(f.ring); f.ring.geometry.dispose(); f.ring.material.dispose();
        const idx = f.lab ? this.labelList.indexOf(f.lab) : -1;
        if (idx >= 0) this.labelList.splice(idx, 1);
        return false;
      }
      f.ring.scale.setScalar(reduce ? 3 : 1 + a * (f.big ? 8 : 4));
      f.ring.material.opacity = (1 - a) * (f.big ? 1 : 0.5);
      if (f.lab) f.lab.opacity = 1 - a * a;
      return true;
    });
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this._drawLabels();
  }
}

function midpoint(pts) {
  let L = 0; const seg = [];
  for (let i = 1; i < pts.length; i++) { const l = Math.hypot(...sub(pts[i], pts[i - 1])); seg.push(l); L += l; }
  let acc = 0;
  for (let i = 1; i < pts.length; i++) {
    if (acc + seg[i - 1] >= L / 2) { const f = (L / 2 - acc) / (seg[i - 1] || 1); return add(pts[i - 1], scale(sub(pts[i], pts[i - 1]), f)); }
    acc += seg[i - 1];
  }
  return pts[0];
}

function helix(a, dir, len, r, turns) {
  const u = norm(Math.abs(dir[1]) < 0.9 ? cross(dir, [0, 1, 0]) : cross(dir, [1, 0, 0]));
  const v = cross(dir, u);
  const pts = [a];
  const n = turns * 16;
  for (let i = 0; i <= n; i++) {
    const f = i / n, th = 2 * Math.PI * turns * f;
    pts.push(add(add(a, scale(dir, len * f)), add(scale(u, r * Math.cos(th)), scale(v, r * Math.sin(th)))));
  }
  return pts;
}
