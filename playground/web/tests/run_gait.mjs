// Smoke test: open-loop reference gait walks cleanly for the full requested window without falling.
import { makeSim, gaits } from './node_assets.mjs';
import { Runner } from '../src/core/runner.js';

const name = process.argv[2] || 'v5e', secs = +(process.argv[3] || 5);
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
const dist = sim.x - x0;
const finite = Array.from(sim.d.qpos).every(Number.isFinite);
console.log(`${name}: ${why ? 'fell (' + why + ')' : 'alive'} at t=${sim.time.toFixed(2)} s, x=${dist.toFixed(2)} m, ${(sim.time / (ms / 1000)).toFixed(2)}x realtime`);
const ev = {};
for (const e of r.events.list) ev[e.type] = (ev[e.type] || 0) + 1;
console.log(ev);
sim.dispose();
if (!finite || why || dist < 5.0 || !ev.touchdown || !ev.gst_engage || !ev.toe_snap) {
  console.error(`FAIL: ${name} did not sustain ${secs} s clean walking (>= 5.0 m with touchdown/gst_engage/toe_snap)`);
  process.exit(1);
}
