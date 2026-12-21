// Smoke test: a keyframe gait runs end to end on browser physics with finite state and gait events.
import { makeSim, gaits } from './node_assets.mjs';
import { Runner } from '../src/core/runner.js';

const name = process.argv[2] || 'v5e', secs = +(process.argv[3] || 6);
const sim = await makeSim(undefined, 'planar');
sim.gantry.on = false;
const r = new Runner(sim, gaits()[name]);
r.reset();
const t0 = performance.now();
let why = null;
const x0 = sim.x;
while (sim.time < secs) {
  r.step();
  if ((why = sim.collapsed())) break;
}
const ms = performance.now() - t0;
const finite = Array.from(sim.d.qpos).every(Number.isFinite);
console.log(`${name}: ${why ? 'fail ' + why : 'alive'} at t=${sim.time.toFixed(2)} s, x=${(sim.x - x0).toFixed(2)} m, ${(sim.time / (ms / 1000)).toFixed(2)}x realtime`);
const ev = {};
for (const e of r.events.list) ev[e.type] = (ev[e.type] || 0) + 1;
console.log(ev);
if (!finite || sim.time < 1.0 || !ev.touchdown) {
  console.error('FAIL: smoke run did not sustain finite walking for >= 1.0 s with touchdowns');
  process.exit(1);
}
