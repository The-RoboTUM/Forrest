"""Make the left leg's tendon pre-stretch identical to the right leg's at Isaac's start pose.

Used by: `forrest-symmetrize-model`; wrote `models/proposed_sym.xml`.

The converter fits each leg's rest lengths against that leg's own CAD geometry, and the CAD legs are not exact mirror
images, so at the start pose the left tendons end up stretched by fractions of a millimetre where the right ones are
exactly taut (GST +0.99 mm, DFT +0.36 mm, KFT +0.14 mm on the proposed model). With 38-100 kN/m cables that is tens of newtons,
enough to make the robot's dynamics left/right asymmetric, which the mirror augmentation in training assumes they
are not.

For every tendon this sets the left rest length (all three cable versions) to
    L0_left = length_left(q0) - (length_right(q0) - L0_right)
using each side's active cable version at the start pose, so both legs start with the same stretch / slack.

    forrest-symmetrize-model models/proposed.xml \
        --out models/proposed_sym.xml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco

from forrest_mujoco.sim.start_pose import isaac_init_qpos
from forrest_mujoco.sim.tendon_switch import TendonStateSwitcher


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xml", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(str(args.xml))
    d = mujoco.MjData(m)
    d.qpos[:] = isaac_init_qpos(m)
    mujoco.mj_forward(m, d)
    sw = TendonStateSwitcher(m)
    sw.apply(m, d)
    mujoco.mj_forward(m, d)

    def active(side: str, base: str) -> int:
        try:
            return sw.effective(f"{side}_{base}")[0]
        except KeyError:
            return m.tendon(f"{side}_{base}").id

    spec = mujoco.MjSpec.from_file(str(args.xml))
    bases = sorted(
        {
            m.tendon(t).name[2:].removesuffix("_j5").removesuffix("_j6")
            for t in range(m.ntendon)
            if m.tendon(t).name.startswith("r_") and "lock" not in m.tendon(t).name
        }
    )
    for base in bases:
        r, l = active("r", base), active("l", base)
        stretch_r = d.ten_length[r] - m.tendon_lengthspring[r, 1]
        new_l0 = d.ten_length[l] - stretch_r
        for suffix in ("", "_j5", "_j6"):
            name = f"l_{base}{suffix}"
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, name) < 0:
                continue
            t = spec.tendon(name)
            lo, hi = t.springlength
            t.springlength = [new_l0 if abs(lo - hi) < 1e-12 else lo, new_l0]
        old_stretch_l = d.ten_length[l] - m.tendon_lengthspring[l, 1]
        print(
            f"{base:6s} right stretch {stretch_r * 1e3:+7.2f} mm | left {old_stretch_l * 1e3:+7.2f} -> {stretch_r * 1e3:+7.2f} mm"
            f"  (left rest {m.tendon_lengthspring[l, 1]:.5f} -> {new_l0:.5f} m)"
        )
    spec.compile()
    args.out.write_text(spec.to_xml())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
