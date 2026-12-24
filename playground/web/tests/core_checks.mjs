// Regression tests for core invariants: ctrlSub, multi-instance isolation, withView forces, Watch torque reset, phase0, jointRange.
import assert from 'node:assert/strict';
import { makeSim, gaits } from './node_assets.mjs';
import { Runner, ctrlSub } from '../src/core/runner.js';
import { KeyframeGait } from '../src/core/gait.js';
import { Events } from '../src/core/events.js';
import { Recording, applyRecordedState } from '../src/core/recording.js';
import { FrameGeom } from '../src/view/geom.js';

// 1. Multi-instance isolation (no mutable module-level globals) + ctrlSub sanity
const simA = await makeSim('proposed', 'hung');
const simB = await makeSim('hardware', 'planar');
assert.equal(simA.modelName, 'proposed');
assert.equal(simB.modelName, 'hardware');
assert.equal(Number.isInteger(ctrlSub(simA)) && ctrlSub(simA) > 0, true, 'ctrlSub(simA) must be positive integer');
assert.equal(ctrlSub(simA), 5);
assert.equal(ctrlSub(simB), 5);

// 2. withView() populates dv.qfrc_applied from frame.hw.jtau and restores live state afterward
const g = gaits().v5e;
const r = new Runner(simA, g);
r.reset();
for (let i = 0; i < 150; i++) r.step();
const liveTime = simA.time;
const liveHeat = Float64Array.from(simA.hw.heat);
const geom = new FrameGeom(simA);
let viewedMotorTorque = 0;
simA.withView(r.history.at(0.15), () => {
  const F = geom.frame();
  viewedMotorTorque = Math.max(
    Math.abs(F.legs.l.drivers.hip.parts.motor),
    Math.abs(F.legs.l.drivers.winch.parts.motor),
    Math.abs(F.legs.r.drivers.hip.parts.motor),
    Math.abs(F.legs.r.drivers.winch.parts.motor),
  );
});
assert.ok(viewedMotorTorque > 0.1, `expected non-zero motor torque in withView(), got ${viewedMotorTorque}`);
assert.equal(simA.time, liveTime);
assert.deepEqual(simA.hw.heat, liveHeat);

// 3. applyRecordedState() clears stale motor torques in Watch mode
const rec = new Recording({
  format: 'forrest-playground-recording/1',
  title: 'tiny',
  kind: 'test',
  time: [0, 0.02],
  base: { x: [0, 0.1], z: [1.2, 1.2], pitch: [0, 0] },
  joints: { [simA.roles.hip('l')]: [0.1, 0.2] },
});
applyRecordedState(simA, rec, 0.01);
assert.equal(Math.max(...simA.hw.jtau.map(Math.abs)), 0, 'applyRecordedState must zero hw.jtau');
assert.equal(Math.max(...Array.from(simA.d.qfrc_applied, Math.abs)), 0, 'applyRecordedState must zero qfrc_applied');

// 4. KeyframeGait phase0 consistency, missing T_start default, unsorted keys, & jointRange()
const kg = new KeyframeGait(simA, { ...g, phase0: 0.25 });
assert.ok(Math.abs(kg.legPhase(0) - 0.25) < 1e-12);
assert.ok(Math.abs(kg.legPhase(1) - 0.75) < 1e-12);
const kgMin = new KeyframeGait(simA, { T: 0.8, hip: [[0.5, -0.2], [0.0, 0.2]], winch: [[0.5, -1.0], [0.0, 0.5]] });
assert.equal(kgMin.period(0), 0.8);
assert.equal(kgMin.period(0.4), 0.8);
assert.ok(Array.from(kgMin.targets(0.4)).every(Number.isFinite), 'minimal gait without T_start must produce finite targets');
const [lo, hi] = simA.jointRange(simA.roles.ankle('l'));
assert.ok(lo < hi && Number.isFinite(lo) && Number.isFinite(hi));

// 5. withView() restores gantry force on planar setup
const rB = new Runner(simB, g);
rB.gaitOn = false;
rB.reset({ launch: false });
for (let i = 0; i < 40; i++) rB.step();
const fB = rB.history.at(0.05);
let viewedGantryF = 0;
simB.withView(fB, () => {
  viewedGantryF = simB.d.qfrc_applied[simB.dadr('base_tz')];
});
assert.ok(Math.abs(viewedGantryF - fB.gantry) < 1e-6, `withView must restore gantry force (${viewedGantryF} vs ${fB.gantry})`);

// 6. Events.update(dt) debounces by actual elapsed dt (for variable-dt Watch mode) & prime({ quiet: false }) doesn't drop events
const ev = new Events(simB);
ev.reset();
simB.footF[0][2] = 0;
ev.prime({ quiet: false });
simB.footF[0][2] = 50;
ev.update(0.016); // single 60 Hz Watch frame >= 0.01 s debounce
const fired = ev.take();
assert.ok(fired.some(e => e.type === 'touchdown' && e.side === 'l'), 'expected immediate touchdown when elapsed dt >= 0.01 s');

simA.dispose();
simB.dispose();
console.log('core_checks: all assertions passed');
