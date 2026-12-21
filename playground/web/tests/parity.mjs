// Parity of the JS port (tendon switch, hardware_v1 motors, keyframe player) with WarpSim: replays every trace
// in bundle/reference/ (written by adapter/reference.py) and fails beyond its tolerance.
// If upstream changes the motor model or the tendon network, this fails until web/src/core follows.
import { makeSim, references, robot } from './node_assets.mjs';
import { J, SIDES, TENDONS } from '../src/core/forrest.js';
import { Runner, ctrlSub } from '../src/core/runner.js';

const refs = references();
if (!refs.length) {
  console.error('FAIL: no reference traces found in bundle/reference/ (build bundle without --skip-reference)');
  process.exit(1);
}

let failed = 0;
for (const ref of refs) {
  const sim = await makeSim(ref.model || robot.default_model || Object.keys(robot.models)[0], ref.mode);
  sim.gantry.on = false;
  const r = new Runner(sim, ref.gait_table);
  r.reset();
  const tol = ref.tolerance;
  const joints = Object.keys(ref.joint_qposadr).filter(n => !n.startsWith('base_') && sim.jid(n) >= 0);
  const toeJoints = new Set(SIDES.flatMap(s => [J.mtp(s), J.toe(s)]));
  const tendons = SIDES.flatMap(s => TENDONS.map(t => `${s}_${t}`)).filter(tn => ref.tendons.includes(tn));
  let worst = { joint: [0, ''], toe: [0, ''], tendon: [0, ''] }, agree = 0, n = 0;
  for (let i = 0; i < ref.time.length; i++) {
    for (let k = 0; k < ctrlSub(); k++) r.step();
    for (const j of joints) {
      const d = Math.abs(sim.q(j) - ref.qpos[i][ref.joint_qposadr[j]]) * 57.29578;
      const key = toeJoints.has(j) ? 'toe' : 'joint';
      if (d > worst[key][0]) worst[key] = [d, j];
    }
    for (const tn of tendons) {
      const d = Math.abs(sim.d.ten_length[sim.nameId('mjOBJ_TENDON', tn)] - ref.ten_length[i][ref.tendons.indexOf(tn)]) * 1000;
      if (d > worst.tendon[0]) worst.tendon = [d, tn];
    }
    ref.switch_names.forEach((nm, gi) => { n++; if (sim.groupOf[nm].state === ref.state[i][gi]) agree++; });
  }
  const checks = [
    ['joint', worst.joint[0], tol.joint_deg, '°'],
    ['toe', worst.toe[0], tol.toe_deg, '°'],
    ['tendon', worst.tendon[0], tol.tendon_mm, ' mm'],
    ['switch agreement', agree / n, tol.switch_agree, ''],
  ];
  const bad = checks.filter(([name, v, lim]) => !Number.isFinite(v) || (name === 'switch agreement' ? v < lim : v > lim));
  failed += bad.length;
  console.log(`${bad.length ? 'FAIL' : 'ok  '} ${ref.gait} ${ref.mode} ${ref.seconds}s: joints ${worst.joint[0].toFixed(2)}° (${worst.joint[1]}), toe ${worst.toe[0].toFixed(2)}°, tendons ${worst.tendon[0].toFixed(2)} mm, switch ${(100 * agree / n).toFixed(1)} %`);
  for (const [name, v, lim, u] of bad) console.log(`     ${name}: ${name === 'switch agreement' ? (100 * v).toFixed(1) + ' %' : v.toFixed(2) + u} vs tolerance ${name === 'switch agreement' ? 100 * lim + ' %' : lim + u}`);
}
process.exit(failed ? 1 : 0);
