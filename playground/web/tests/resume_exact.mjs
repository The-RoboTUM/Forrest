// Resuming from a recorded step must reproduce the continuous run exactly (and slow motion never changes physics).
import { makeSim, gaits } from './node_assets.mjs';
import { Runner } from '../src/core/runner.js';
const sim = await makeSim('proposed', 'planar');
sim.gantry.fade = 0.4;
const r = new Runner(sim, gaits().v5e);
r.reset();
const N = 1500, M = 600; // continuous 3 s; resume from 1.2 s
for (let i = 0; i < N; i++) r.step();
const ref = Float64Array.from(sim.d.qpos);
const i0 = r.history.index(r.history.time(0) + M * sim.dt);
r.resumeAt(i0);
while (sim.d.time < r.history.time(0) + N * sim.dt - 1e-9) r.step();
let maxd = 0;
for (let k = 0; k < ref.length; k++) maxd = Math.max(maxd, Math.abs(ref[k] - sim.d.qpos[k]));
console.log(`resume at ${(M * sim.dt).toFixed(2)} s, compare at ${(N * sim.dt).toFixed(2)} s: max |dq| = ${maxd.toExponential(2)} ${maxd === 0 ? '(bit-identical)' : ''}`);
console.log(`history: ${r.history.n} steps, ${(r.history.buf.byteLength / 1e6).toFixed(1)} MB`);
