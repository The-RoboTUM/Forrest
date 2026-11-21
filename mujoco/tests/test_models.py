"""The shipped native-tendon models: they load, start in the right pose, and keep known fixes."""

import mujoco
import numpy as np
import pytest

from forrest_mujoco.paths import PROFILE_MODELS
from forrest_mujoco.sim.start_pose import isaac_init_qpos, reset_to_isaac_init
from forrest_mujoco.sim.tendon_switch import SIDES, SWITCHED, TendonStateSwitcher

pytestmark = pytest.mark.meshes

MODELS = sorted(PROFILE_MODELS.items())


@pytest.mark.parametrize("name,path", MODELS)
def test_model_loads(name, path):
    m = mujoco.MjModel.from_xml_path(str(path))
    assert m.opt.timestep == pytest.approx(0.002)
    for s in SIDES:
        for k in SWITCHED:  # three cable versions per switched tendon
            for suffix in ("", "_j5", "_j6"):
                assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, f"{s}_{k}{suffix}") >= 0


@pytest.mark.parametrize("name,path", MODELS)
def test_kft_spool_is_rigid(name, path):
    """Regression: with MuJoCo's default impedance the KFT spool slid up to 7.5 mm under load (docs/tendons.md)."""
    m = mujoco.MjModel.from_xml_path(str(path))
    for s in SIDES:
        eq = m.eq(f"{s}_kft_spool_winch")
        assert eq.solimp[0] >= 0.999 and eq.solimp[1] >= 0.999


def test_start_pose_is_consistent(training_model):
    m = training_model
    d = mujoco.MjData(m)
    reset_to_isaac_init(m, d)
    assert np.allclose(d.qpos, isaac_init_qpos(m))
    for s in SIDES:  # spool slider sits where its equality puts it
        eq = m.eq(f"{s}_kft_spool_winch")
        q8 = d.qpos[m.joint(f"{s}8_knee_flexor").qposadr[0]]
        assert d.qpos[m.joint(f"{s}_kft_spool_slide").qposadr[0]] == pytest.approx(eq.data[0] + eq.data[1] * q8)


def test_gst_fully_wrapped_when_standing(training_model):
    m = training_model
    d = mujoco.MjData(m)
    reset_to_isaac_init(m, d)
    sw = TendonStateSwitcher(m)
    sw.forward_passive(m, d)
    assert {sw.effective(f"{s}_gst")[1] for s in SIDES} == {"A"}


def test_stands_for_half_a_second(training_model):
    """Motors hold the start pose: the robot must not collapse (j5 snap-through) in the first 0.5 s."""
    m = training_model
    d = mujoco.MjData(m)
    reset_to_isaac_init(m, d)
    sw = TendonStateSwitcher(m)
    z0 = d.qpos[2]
    j5 = [m.joint(f"{s}5_metatarsophalangeal").qposadr[0] for s in SIDES]
    mujoco.set_mjcb_control(lambda m_, d_: sw.apply(m_, d_))
    try:
        while d.time < 0.5:
            mujoco.mj_step(m, d)
    finally:
        mujoco.set_mjcb_control(None)
    assert np.all(np.isfinite(d.qpos))
    assert d.qpos[2] > z0 - 0.15
    assert np.all(np.degrees(d.qpos[j5]) < -15)  # j5 holds its stance stop (-20 deg)
