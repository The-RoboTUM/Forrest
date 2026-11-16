#!/usr/bin/env python3
"""Re-derive tendon rest lengths after changing attachment geometry.

When the attachment points of a tendon move, its path length at every pose changes. To keep the
tendon's behaviour at a reference pose (default: the stance pose, all chain joints 0), the rest
length is shifted by exactly the change in path length there, so its stretch/slack at that pose is
unchanged:

    delta = rest_length - path(q)      (DFT, EDT-1, EDT-2, KFT; tendon taut when delta <= 0)
    new_rest = old_rest + path_new(q_ref) - path_old(q_ref)

With ``--engage`` the listed tendons instead get the rest length at which they are exactly taut
(zero stretch) at the reference pose, i.e. they start pulling as soon as the joints move further in the
tightening direction. The reference pose defaults to Isaac Lab's start pose (scripts/start_pose.py).

Usage:
    python tools/derive_rest_lengths.py --reference src/configs/forrest/default \
        --profile src/configs/forrest/figure1 --tendons edt1 edt2 --engage dft --write
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.modules.setdefault("isaaclab.curriculums", MagicMock())
sys.modules.setdefault("isaaclab.curriculums.command_bins", MagicMock())

from isaaclab.tendons.models.analytic.analytic_energy_model import AnalyticTendonEnergyModel  # noqa: E402
from isaaclab.tendons.models.analytic.constants import dummy_randomization  # noqa: E402
from isaaclab.tendons.models.analytic.tendon_data import TendonData  # noqa: E402
from isaaclab.tendons.parameter_loader import load_forrest_parameter_config  # noqa: E402

sys.path.insert(0, str(REPO / "scripts"))
from start_pose import ISAAC_CHAIN_POSE  # noqa: E402

LENGTH_KEYS = {"dft": "dft", "edt1": "edt1", "edt2": "edt2", "kft": "kft"}


def deltas(params, q):
    tc = params.to_tendon_constants(device="cpu")
    td = TendonData(1, randomization_ranges=dummy_randomization, tc=tc, device="cpu")
    out = AnalyticTendonEnergyModel(td).delta_lengths(torch.tensor(np.array([q, q]), dtype=torch.float32)).as_dict()
    return {k: float(v[0]) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, required=True, help="profile whose behaviour is kept")
    ap.add_argument("--profile", type=Path, required=True, help="profile with the new geometry")
    ap.add_argument("--tendons", nargs="*", default=["edt1", "edt2"], choices=sorted(LENGTH_KEYS),
                    help="keep the reference's stretch at the pose")
    ap.add_argument("--engage", nargs="*", default=[], choices=sorted(LENGTH_KEYS),
                    help="make exactly taut (zero stretch) at the pose")
    ap.add_argument("--pose", type=float, nargs=5, default=list(ISAAC_CHAIN_POSE),
                    help="chain angles j3 j4 j5 j6 j8 [rad] (default: Isaac start pose)")
    ap.add_argument("--write", action="store_true", help="write the lengths into <profile>/base.yaml")
    args = ap.parse_args()

    ref = load_forrest_parameter_config(args.reference)
    new = load_forrest_parameter_config(args.profile)
    d_ref = deltas(ref, args.pose)
    for k in args.engage:
        d_ref[k] = 0.0  # target: zero stretch at the pose
    args.tendons = list(args.tendons) + [k for k in args.engage if k not in args.tendons]
    for k in args.tendons:  # evaluate the new geometry with the REFERENCE rest lengths (makes the tool idempotent)
        new.tendons.baseline.lengths[LENGTH_KEYS[k]] = float(ref.tendons.baseline.lengths[LENGTH_KEYS[k]])
    d_tmp = deltas(new, args.pose)
    lengths = {}
    print(f"reference pose (j3 j4 j5 j6 j8) [deg] = {np.round(np.degrees(args.pose), 1).tolist()}   engage: {args.engage}")
    print(f"{'tendon':6s} {'old rest':>9s} {'path change':>12s} {'new rest':>9s}   stretch at pose (= -delta): ref {'':>2s} new")
    for k in args.tendons:
        old = float(ref.tendons.baseline.lengths[LENGTH_KEYS[k]])
        shift = -(d_tmp[k] - d_ref[k])  # = path_new - path_old
        lengths[k] = old + shift
        new.tendons.baseline.lengths[LENGTH_KEYS[k]] = lengths[k]
    d_new = deltas(new, args.pose)
    for k in args.tendons:
        old = float(ref.tendons.baseline.lengths[LENGTH_KEYS[k]])
        print(f"{k:6s} {old:9.5f} {lengths[k] - old:+12.5f} {lengths[k]:9.5f}   {-d_ref[k] * 1e3:+8.2f} mm {-d_new[k] * 1e3:+8.2f} mm")

    if args.write:
        path = args.profile / "base.yaml"
        text = path.read_text()
        block = (
            "    lengths:  # derived by tools/derive_rest_lengths.py at the Isaac start pose: "
            f"{', '.join(k for k in args.tendons if k not in args.engage)} keep the reference stretch"
            + (f"; {', '.join(args.engage)} exactly taut" if args.engage else "")
            + "\n"
        )
        block += "".join(f"      {LENGTH_KEYS[k]}: {lengths[k]:.6f}\n" for k in args.tendons)
        text = re.sub(r"    lengths:  # derived.*?(?=\n    \S|\n  \S|\n\S|\Z)\n?", "", text, flags=re.S)  # replace previous block
        anchor = "  baseline:\n"
        assert anchor in text, "profile must define tendons.baseline"
        text = text.replace(anchor, anchor + block, 1)
        path.write_text(text)
        print(f"\nwrote rest lengths into {path}")


if __name__ == "__main__":
    main()
