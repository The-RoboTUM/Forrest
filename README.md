# Forrest
This Repo is the single source of truth for the software cluster.

# Get Started

### Set up and Installation

```bash
sudo apt install python3-venv git          # if python3-venv isn't installed
git clone git@github.com:The-RoboTUM/Forrest.git && cd Forrest
unset PYTHONPATH                           # only if ROS is sourced
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # must be run from the repo root
forrest-decimate-meshes                    # meshes_decimated/ is gitignored, so a fresh clone doesn't have it
```

### Or: Docker (Windows, macOS, Linux)

The dev container has the same packages, torch with CUDA when an NVIDIA GPU is present (CPU otherwise), and the
MuJoCo viewer through WSLg (Windows), X11 (Linux) or XQuartz (macOS). The repository is mounted at `/forrest`, so
edits on the host are live. The first start builds the image and generates the decimated meshes.

```bash
./container.bash -t                        # Linux / macOS: build if needed, start, open a shell
./container.bash --test                    # fast test suites
./container.bash --run -- forrest-train --dry-run
```
```powershell
.\container.ps1 -t                         # Windows (Docker Desktop, WSL2 backend)
```

`--help` lists every option (`-s` stop, `-d` remove, `-b` rebuild, `--no-gpu`, `--no-gui`, `--status`).

### Run tests
```bash
cd mujoco
pytest -m "not slow"
```


### Training

This prints the resolved config, model and profile.
```bash
forrest-train --dry-run
```

This passes if it gets through the 20 iterations without crashing and writes checkpoints to logs/rsl_rl/forrest_mujoco/<timestamp>_smoke/. The first run is slow because Warp compiles its kernels.
```bash
forrest-train --run-name smoke --num-envs 512 --max-iterations 20 --save-interval 10
```

This loads the checkpoint, prints gait stats, writes an MP4
```bash
forrest-play logs/rsl_rl/forrest_mujoco/<run> --speed 2.0
```

a policy that already works, in the viewer
```bash
forrest-view robust_v1 --speed 2.0          # short name, folder name or path of a folder in policies/
```

### Validation

TODO: see [isaac/README.md](isaac/README.md)

# Repo structure and Ownership

The repo has these folders. Dependencies point one way: `models/` + `tendons/` → `core/` → `mujoco/`, `isaac/` (and later ROS 2); they only meet in `policies/`.

![architecture diagram](./docs/architecture.svg?raw=true "architecture diagram")

### models/
- includes the robot description: URDF (for Isaac), MJCF (for MuJoCo) and meshes
- TODO: MJCF should be generated here
- `models/v1/` holds the physical parameters (`tendons.yaml`, `actuators.yaml`, `robot.yaml`, `sim2real.yaml`, `sensors.json`); a model version is frozen once a policy is trained on it
- TODO: add system parameters from IsaacNext's `configs/forrest/` here
- Owner: System Identification team

### tendons/
- includes an analytic tendon model as a python package
- see [Tendon_modeling_notes.pdf](docs/Tendon_modeling_notes.pdf) for more details
- this model is exported as a package and independently imported by mujoco/ and isaac/
- MuJoCo uses it to build its native tendons
- Isaac can apply its torques every simulation step
- Owner: System Identification team

### core/
- `forrest_core`: the contract every runtime shares, with no simulator inside
- `ModelSpec` (loads `models/<version>/`), `PolicyInterface` (obs/action layout)
- `versioning/`: `sim_id`, `params/` + `manifest.json` bundles, config diffs
- Owner: RL policy team (changes need a heads-up to the Isaac and Embedded teams)

### mujoco/
- `forrest-build-model` takes the MJCF scene from models/ and adds native MuJoCo tendons fitted to the tendon model
- the resulting model (mujoco/models/) is used to train walking policies, which are written to policies/
- Owner: RL policy team

### policies/
- the hand-off between training and validation: `<author>_<name>_<dd_mm_yyyy>/` with `policy.pt` (`policy.onnx` follows), `README.md` and `params/` (`manifest.json`, `sim.yaml`, `env.yaml`, `model.xml`, ...)
- see [policies/README.md](policies/README.md)

### isaac/
- Isaac loads a USD generated from the robot description and applies tendon torques every simulation step (currently the Identix model by default)
- used to validate the walking policies from MuJoCo (sim-to-sim validation)
- Owner: Validation team or Locomotion team

### docs/
- [Tendon_modeling_notes.pdf](docs/Tendon_modeling_notes.pdf) 


# Legal

### License
 
Copyright 2026 NEXT Prototypes e.V. and the RoboTUM Humanoid contributors
 
Licensed under the [Apache License, Version 2.0](LICENSE). You may not use this project except in compliance with the License. Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.
 
"RoboTUM" and "NEXT Prototypes" are names of NEXT Prototypes e.V. The license does not grant permission to use these names or logos (see Section 6 of the license).
 
### Contributors
 
<!-- TODO: check this link or list the team members or link to the GitHub contributors page -->
 
Developed by the RoboTUM Humanoid team. See the [contributors](https://github.com/The-RoboTUM/Forrest/graphs/contributors) page for everyone involved.

### Citation
 
If you use this software in academic work, please cite it:
 
```bibtex
@software{robotum_humanoid,
  author       = {RoboTUM Humanoid Team},
  title        = {RoboTUM Humanoid},
  organization = {NEXT Prototypes e.V.},
  year         = {2026},
  url          = {https://github.com/The-RoboTUM/Forrest}
}
```
 
### Contact
 
- RoboTUM, an initiative of NEXT Prototypes e.V.
- Website: https://www.robotum.info/impressum
- Email: outreach@robotum.info