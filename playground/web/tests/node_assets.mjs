// Loads the generated bundle (../../bundle) for Node tests, exactly as the website does in the browser.
import loadMujoco from '@mujoco/mujoco';
import fs from 'node:fs';
import { ForrestSim, configureRobot } from '../src/core/forrest.js';

export const BUNDLE = new URL('../../bundle/', import.meta.url);
const json = p => JSON.parse(fs.readFileSync(new URL(p, BUNDLE), 'utf8'));
export const robot = json('robot.json');

export async function makeSim(model = robot.default_model || Object.keys(robot.models)[0], mode = 'planar') {
  configureRobot(robot, model);
  const mj = await loadMujoco();
  const meshes = {};
  for (const f of robot.models[model].collision_meshes) meshes[f] = new Uint8Array(fs.readFileSync(new URL('meshes/' + f, BUNDLE)));
  const xml = fs.readFileSync(new URL(`models/${model}_${mode}.xml`, BUNDLE), 'utf8');
  return new ForrestSim(mj, { xml, meshes, plant: robot.models[model], mode, model });
}
export const gaits = () => json('gaits.json').gaits;
export const references = () => fs.readdirSync(new URL('reference/', BUNDLE)).map(f => json('reference/' + f));
