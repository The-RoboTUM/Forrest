#!/usr/bin/env python3
"""Plot native MuJoCo tendons vs the analytic tendon model side by side.

Top row: tendon stretch (L - L0, i.e. -delta_l) along single-joint sweeps from the stance pose.
Bottom row: joint angles / base height when both versions are simulated from the 'stance' keyframe
(springs only on both sides, so the comparison is like for like).

Writes outputs/tendon_comparison.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_native_tendons as B  # noqa: E402
import compare_tendon_dynamics as C  # noqa: E402

NATIVE, ANALYTIC = "#2a78d6", "#eb6834"  # validated categorical slots 1-2
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
OUT = B.REPO / "outputs" / "tendon_comparison.png"


def sweep(m, an, tendon, joint, lo, hi, base=None, n=121):
    leg = B.LEGS[0]
    Q = np.tile(np.zeros(5) if base is None else np.asarray(base, float), (n, 1))
    Q[:, joint] = np.linspace(lo, hi, n)
    L, _ = B.mujoco_lengths(m, leg, Q)
    dl, _ = an.deltas_and_grads(Q)
    L0 = m.tendon_lengthspring[m.tendon(f"r_{tendon}").id, 1]
    return np.degrees(Q[:, joint]), (L[tendon] - L0) * 1e3, -dl[tendon] * 1e3


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, fontsize=8.5, color=INK2)
    ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def two_lines(ax, x, native, analytic, slack_line=False):
    if slack_line:
        ax.axhline(0, color=INK2, lw=0.8, ls=":")
        ax.text(x[0], 0, " slack below", fontsize=7, color=INK2, va="top")
    ax.plot(x, analytic, color=ANALYTIC, lw=2, label="Analytic model (old)")
    ax.plot(x, native, color=NATIVE, lw=2, ls=(0, (5, 2)), label="Native MuJoCo tendons (new)")


def main():
    an = B.Analytic()
    m = mujoco.MjModel.from_xml_path(str(C.NATIVE_XML))
    m_springs = mujoco.MjModel.from_xml_path(str(C.NATIVE_XML))
    m_springs.tendon_damping[:] = 0.0
    m_base = mujoco.MjModel.from_xml_path(str(C.BASE_XML))

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.08, hspace=0.45, wspace=0.25)

    # --- top row: geometry sweeps ---
    x, n_, a_ = sweep(m, an, "gst", 2, -0.349, 0.349)
    two_lines(axes[0, 0], x, n_, a_, slack_line=True)
    style(axes[0, 0], "GST stretch vs MTP joint (J5)\ncable lifts off pulleys at the ends", "r5 angle [deg]", "stretch [mm]")

    x, n_, a_ = sweep(m, an, "kft", 0, -1.5708, 0.349, base=[0, 0, 0, 0, -1.5])
    two_lines(axes[0, 1], x, n_, a_, slack_line=True)
    style(axes[0, 1], "KFT stretch vs knee (J3), winch wound -1.5 rad\n>180° of cable on the winch", "r3f angle [deg]", "stretch [mm]")

    x, n_, a_ = sweep(m, an, "edt2", 1, -0.28, 1.6)
    two_lines(axes[0, 2], x, n_, a_, slack_line=True)
    style(axes[0, 2], "EDT2 stretch vs ankle (J4)", "r4f angle [deg]", "stretch [mm]")

    # --- bottom row: rollouts (springs only on both sides) ---
    dur = 1.0
    tn, qn, zn, wn, _, names = C.rollout(m_springs, dur)
    ta, qa, za, wa, _, _ = C.rollout(m_base, dur, C.AnalyticTorqueController(m_base, an))
    k = min(len(tn), len(ta))
    for ax, jname, title in [
        (axes[1, 0], "r3f_femorotibial_front", "Knee (r3f) while the robot falls"),
        (axes[1, 1], "r6_interphalangeal", "Toe (r6): lightest joint, most sensitive"),
    ]:
        j = names.index(jname)
        two_lines(ax, tn[:k], np.degrees(qn[:k, j]), np.degrees(qa[:k, j]))
        style(ax, title, "time [s]", "angle [deg]")
    two_lines(axes[1, 2], tn[:k], zn[:k] * 100, za[:k] * 100)
    style(axes[1, 2], "Base height", "time [s]", "z [cm]")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(
        f"Forrest tendons: analytic Python model vs native MuJoCo   "
        f"(sim speed {dur / wa:.1f}x vs {dur / wn:.1f}x real time)",
        x=0.06,
        ha="left",
        fontsize=12,
        color=INK,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=130, facecolor=SURFACE)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
