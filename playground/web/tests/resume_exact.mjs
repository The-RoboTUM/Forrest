// Resuming from a recorded step must reproduce the continuous run bit-identically (and slow motion never changes physics).
import { makeSim, gaits } from './node_assets.mjs';
import { Runner } from '../src/core/runner.js';

const sim = await makeSim(undefined, 'planar');
sim.gantry.fade = 0.4;
const r = new Runner(sim, gaits().v5e);
r.reset();
const N = 1500, M = 600; // continuous 3 s; resume from 1.2 s
for (let i = 0; i < N; i++) r.step();
const refQ = Float64Array.from(sim.d.qpos);
const refV = Float64Array.from(sim.d.qvel);
const refH = Float64Array.from(sim.hw.heat);

const i0 = r.history.index(r.history.time(0) + M * sim.dt);
r.resumeAt(i0);
while (sim.d.time < r.history.time(0) + N * sim.dt - 1e-9) r.step();

const maxDiff = (a, b) => {
  let d = 0;
  for (let k = 0; k < a.length; k++) d = Math.max(d, Math.abs(a[k] - b[k]));
  return d;
};
const dq = maxDiff(refQ, sim.d.qpos);
const dv = maxDiff(refV, sim.d.qvel);
const dh = maxDiff(refH, sim.hw.heat);
const ok = Number.isFinite(dq) && Number.isFinite(dv) && Number.isFinite(dh) && dq === 0 && dv === 0 && dh === 0;
console.log(`resume at ${(M * sim.dt).toFixed(2)} s, compare at ${(N * sim.dt).toFixed(2)} s: max |dq|=${dq.toExponential(2)}, |dv|=${dv.toExponential(2)}, |dheat|=${dh.toExponential(2)} ${ok ? '(bit-identical)' : '(MISMATCH)'}`);
console.log(`history: ${r.history.n} steps, ${(r.history.buf.byteLength / 1e6).toFixed(1)} MB`);
if (!ok) process.exit(1);
