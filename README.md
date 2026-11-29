# Forrest
This Repo is the single source of truth for the software cluster.

# Get Started

### Set up and Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Training

### 

# Repo structure and Ownership

The Repo consits of five folders that are structured like this:

### models/
- includes the robot description: URDF (for Isaac), MJCF (for MuJoCo) and meshes
- TODO: MJCF should be generated here
- TODO: add system parameters from IsaacNext's `configs/forrest/` here
- TODO: add system parameters from `mujoco/configs/` here
- Owner: System Identification team

### tendons/
- includes an analytic tendon model as a python package
- see [Tendon_modeling_notes.pdf](docs/Tendon_modeling_notes.pdf) for more details
- this model is exported as a package and independently imported by mujoco/ and isaac/
- MuJoCo uses it to build its native tendons
- Isaac can apply its torques every simulation step
- Owner: System Identification team

### mujoco/
- `forrest-build-model` takes the MJCF scene from models/ and adds native MuJoCo tendons fitted to the tendon model
- the resulting model (mujoco/models/) is used to train walking policies (mujoco/policies/)
- Owner: RL policy team

### isaac/
- Isaac loads a USD generated from the robot description and applies tendon torques every simulation step (currently the Identix model by default)
- used to validate the walking policies from MuJoCo (sim-to-sim validation)
- Owner: Validation team or Locomotion team

### docs/
- [Tendon_modeling_notes.pdf](docs/Tendon_modeling_notes.pdf) 