#!/usr/bin/env python3
"""Draw analytic vs native cable paths for each tendon in each engagement state (A-D).

For every (tendon, state) a representative pose is picked (taut if possible, error near the 75th
percentile so differences are visible but typical). The plot shows the lower leg in the sagittal
plane: pulleys, the analytic path ("supposed to happen") and MuJoCo's path ("what happens"),
including the via point MuJoCo needs between the j5 and j6 pulleys.

Writes outputs/tendon_states.png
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
from native_tendons import TendonStateSwitcher  # noqa: E402

NATIVE, ANALYTIC = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE, PULLEY = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb", "#b9b8b2"
OUT = B.REPO / "outputs" / "tendon_states.png"
STATE_KEYS = {
    "gst": ("GST_state_", {"a": "A", "b": "B", "c": "C", "d": "D"}),
    "edt2": ("EDT2_state_", {"a": "A", "b": "B", "c": "C", "d": "D"}),
    "dft": ("DFT_state_", {"a": "A", "b": "B", "c": "C", "d": "D"}),
}
STATE_TEXT = {
    "A": "j5 on, j6 on",
    "B": "j5 off, j6 on",
    "C": "j5 off, j6 off",
    "D": "j5 on, j6 off",
}


def state_of(an, q, tendon):
    prefix, names = STATE_KEYS[tendon]
    f = an.debug_frame(q)
    for k, v in f.items():
        if k.upper().startswith(prefix.upper()) and v:
            return names[k[-1].lower()]
    return None


def native_path(m, d, tendon, switcher=None):
    """World x-z points of the (active) MuJoCo tendon path (lower branch only for GST)."""
    tid = m.tendon(f"r_{tendon}").id
    if switcher is not None and tendon in ("gst", "edt2"):
        switcher.select(m, d)
        tid = switcher.effective(f"r_{tendon}")[0]
    adr, num = d.ten_wrapadr[tid], d.ten_wrapnum[tid]
    pts = np.array(d.wrap_xpos).reshape(-1, 3)[adr : adr + num]  # wrap_xpos is (nwrap, 6): two 3-D points per row
    if tendon == "gst":  # the pulley element is stored as an all-zero point; keep the branch after it
        z = np.where(np.all(np.abs(pts) < 1e-12, axis=1))[0]
        pts = pts[z[0] + 1 :]
    return pts[:, [0, 2]]


def with_arcs(pts, circles, tol=2e-3):
    """Insert arc samples between consecutive points lying on the same pulley circle."""
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        for c, r in circles:
            if abs(np.linalg.norm(a - c) - r) < tol and abs(np.linalg.norm(b - c) - r) < tol and np.linalg.norm(a - b) > 1e-4:
                t0 = np.arctan2(*(a - c)[::-1])
                t1 = np.arctan2(*(b - c)[::-1])
                dt = (t1 - t0 + np.pi) % (2 * np.pi) - np.pi  # shorter way round
                ts = t0 + np.linspace(0, dt, 24)[1:-1]
                out.extend(c + r * np.c_[np.cos(ts), np.sin(ts)])
                break
        out.append(b)
    return np.array(out)


def main():
    an = B.Analytic()
    m = mujoco.MjModel.from_xml_path(str(B.REPO / "models" / "scene_forrest_native_tendons.xml"))
    d = mujoco.MjData(m)
    sw = TendonStateSwitcher(m)
    leg = B.LEGS[0]
    qadr = [m.joint(leg.joints[k]).qposadr[0] for k in B.CHAIN]
    rng = np.random.default_rng(7)
    Q = B.sample_chain(m, leg, rng, 900)
    L, _ = B.mujoco_lengths(m, leg, Q)
    dl, _ = an.deltas_and_grads(Q)

    tendons = ["gst", "edt2", "dft"]
    titles = {"gst": "GST (lower branch)", "edt2": "EDT-2", "dft": "DFT"}
    fig, axes = plt.subplots(3, 4, figsize=(15, 12.5), facecolor=SURFACE)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.9, bottom=0.03, hspace=0.32, wspace=0.08)

    for row, tendon in enumerate(tendons):
        L0 = m.tendon_lengthspring[m.tendon(f"r_{tendon}").id, 1]
        err = (L[tendon] - L0) + dl[tendon]
        states = np.array([state_of(an, q, tendon) for q in Q])
        for col, st in enumerate("ABCD"):
            ax = axes[row, col]
            ax.set_facecolor(SURFACE)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID)
            sel = np.where(states == st)[0]
            if len(sel) == 0:
                ax.text(0.5, 0.5, "state not reached", transform=ax.transAxes, ha="center", color=INK2)
                continue
            taut = sel[dl[tendon][sel] <= 0]
            pool = taut if len(taut) else sel
            pick = pool[np.argsort(np.abs(err[pool]))[int(0.75 * (len(pool) - 1))]]
            q = Q[pick]

            # Native path from MuJoCo at this pose.
            d.qpos[:] = m.qpos0
            d.qpos[qadr] = q
            mujoco.mj_fwdPosition(m, d)
            nat = native_path(m, d, tendon, sw)
            nat_state = sw.effective(f"r_{tendon}")[1] if tendon in ("gst", "edt2") else "-"

            # Analytic path (2-D, J2 at origin) -> world x-z of this leg.
            pw = an.paths(q)
            j2 = d.xpos[m.body(leg.thigh).id][[0, 2]]
            key = "gst_lower" if tendon == "gst" else tendon
            ana = np.array([j2 + p for p in pw[key]])
            J = [j2 + p for p in pw["joints"]]

            circles = [(J[2], 0.10), (J[2], 0.05), (J[3], 0.04), (J[4], 0.01)]
            for c, r in circles[1:] if tendon != "gst" else circles[1:]:
                ax.add_patch(plt.Circle(c, r, fill=False, color=PULLEY, lw=1.2))
            # Links (j4 -> j5 -> j6 -> toe tip) for orientation.
            link = np.array([J[2], J[3], J[4], J[5]])
            ax.plot(link[:, 0], link[:, 1], color=PULLEY, lw=4, solid_capstyle="round", zorder=0)
            for name, c in zip(["j4", "j5", "j6"], J[2:5]):
                ax.text(c[0] + 0.012, c[1], name, fontsize=8, color=INK2, va="center")

            ax.plot(*with_arcs(ana, circles).T, color=ANALYTIC, lw=2.2, label="supposed to (analytic)")
            ax.plot(*with_arcs(nat, circles).T, color=NATIVE, lw=2, ls=(0, (4, 2)), label="what MuJoCo does (native)")
            if nat_state in ("A", "-"):  # the via point is only part of the wrapped version
                via_name = {"gst": "r_gst_via_56", "edt2": "r_edt2_via_56", "dft": "r_dft_via_56"}[tendon]
                v = d.site_xpos[m.site(via_name).id][[0, 2]]
                ax.plot(*v, "o", ms=7, mfc=SURFACE, mec=NATIVE, mew=2, zorder=5)
                ax.annotate("via point", v, xytext=(8, -14), textcoords="offset points", fontsize=7.5, color=INK2)

            allp = np.vstack([ana, nat, link])
            lo, hi = allp.min(0) - 0.03, allp.max(0) + 0.03
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            status = "taut" if dl[tendon][pick] <= 0 else "slack"
            ax.set_title(
                f"{titles[tendon]}  state {st}: {STATE_TEXT[st]}\n"
                f"length error {err[pick] * 1e3:+.1f} mm  ({status}; {len(taut)}/{len(sel)} taut)"
                + (f"  native state {nat_state}" if nat_state != "-" else ""),
                fontsize=9,
                color=INK,
                loc="left",
            )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=10, labelcolor=INK)
    fig.suptitle(
        "Cable paths per engagement state: analytic (supposed to) vs native MuJoCo (what happens)\n"
        "lower leg, sagittal plane; grey = links and pulleys; one representative pose per panel",
        x=0.04,
        ha="left",
        fontsize=12,
        color=INK,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=120, facecolor=SURFACE)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
