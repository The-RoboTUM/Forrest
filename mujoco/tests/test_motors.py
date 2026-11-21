"""Datasheet motor models (forrest_mujoco/sim/motors.py)."""

from forrest_mujoco.sim.motors import AK10_9, HEJ70, hardware_v1_units


def test_datasheet_values():
    assert (HEJ70.peak, HEJ70.cont, HEJ70.curve[-1]) == (63.0, 27.0, (17.8, 0.0))
    assert (AK10_9.peak, AK10_9.cont, AK10_9.curve[-1]) == (53.0, 18.0, (33.5, 0.0))
    for m in (HEJ70, AK10_9):
        speeds = [p[0] for p in m.curve]
        torques = [p[1] for p in m.curve]
        assert speeds == sorted(speeds) and torques == sorted(torques, reverse=True)
        assert torques[0] == m.peak and m.cont < m.peak


def test_actuator_layout():
    units, motors = hardware_v1_units()
    assert len(units) == 6 and len(motors) == 8  # per leg: roll, knee winch, differential pair
    singles = [u for u in units if u[0] == 0]
    diffs = [u for u in units if u[0] == 1]
    assert {u[1][1:] for u in singles} == {"0_acetabulofemoral_roll", "8_knee_flexor"}
    assert all(motors[u[3]] is AK10_9 for u in singles)
    for _kind, swing, lateral, m1, m2 in diffs:
        assert swing.endswith("2_pseudo_acetabulofemoral_flexion") and lateral.endswith("1_acetabulofemoral_lateral")
        assert motors[m1] is motors[m2] is HEJ70
