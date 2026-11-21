#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Draws the dynamic tendon state with matplotlib animation.

Controls:
    Space: Play/Pause
    Left/Right Arrow: Step frame backward/forward (when paused)
    Home/End: Jump to first/last frame
    d: Toggle debug geometry helper lines
    i: Toggle detailed debug info text

Usage:
    python analysis/draw_tendon_action.py
    python analysis/draw_tendon_action.py --save output.mp4
    python analysis/draw_tendon_action.py --record
    python analysis/draw_tendon_action.py --real-time
    python analysis/draw_tendon_action.py --show-debug-geometry --show-debug-text
    python analysis/draw_tendon_action.py --stride 5
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import datetime
from pathlib import Path

# analytic tendon model (isaaclab.tendons) from the IsaacNext checkout next to this repo
from forrest_mujoco.tendons.analytic import isaaclab_tendons  # noqa: E402

isaaclab_tendons()
# analytic visualization package from the IsaacNext checkout next to this repo (override: ISAACNEXT_DIR)
sys.path.append(os.path.join(os.environ.get("ISAACNEXT_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "IsaacNext")), "source", "isaaclab"))

# Mock isaaclab.curriculums to support standalone parameter loading
from unittest.mock import MagicMock
mock_module = MagicMock()
sys.modules['isaaclab.curriculums'] = mock_module
sys.modules['isaaclab.curriculums.command_bins'] = mock_module
mock_module.CommandBinCurriculumParameters = MagicMock

DEFAULT_ALPHA_2_DEG = 280.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Animate tendon kinematics")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("outputs/gst_data_left.jsonl"),
        help="JSONL tendon debug data file (default: outputs/gst_data_left.jsonl).",
    )
    parser.add_argument(
        "--save",
        type=str,
        metavar="FILE",
        help="Save animation to MP4 file instead of displaying.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Save a timestamped MP4 to outputs/ in the repository root.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second for saved video (default: 30).",
    )
    parser.add_argument(
        "--real-time",
        action="store_true",
        help="Play according to wall-clock time and skip frames when rendering is slow.",
    )
    parser.add_argument(
        "--data-fps",
        type=float,
        default=20.0,
        help="Source data frame rate used by --real-time (default: 20).",
    )
    parser.add_argument(
        "--alpha-2-deg",
        type=float,
        default=DEFAULT_ALPHA_2_DEG,
        help=f"Base link angle in degrees (default: {DEFAULT_ALPHA_2_DEG:.1f}).",
    )
    parser.add_argument(
        "--parameters-file",
        "--parameters_file",
        dest="parameters_file",
        type=str,
        default=None,
        help="Path to a Forrest parameter YAML file or profile directory.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print timestamped progress messages.",
    )
    parser.add_argument(
        "--single-plot",
        action="store_true",
        help="Draw all tendons on one shared axis with separate active/inactive color pairs.",
    )
    parser.add_argument(
        "--show-debug-geometry",
        action="store_true",
        help="Show helper x/h geometry lines next to tendon paths.",
    )
    parser.add_argument(
        "--show-debug-text",
        action="store_true",
        help="Show detailed debug conditions in the side panels.",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Disable per-frame geometry assertions while animating/saving.",
    )
    parser.add_argument(
        "--stride",
        "--step",
        "--nth",
        type=int,
        default=1,
        help="Only draw/save every nth frame (e.g. 2 for every second frame).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.parameters_file:
        os.environ["ISAACNEXT_FORREST_CONFIG"] = args.parameters_file

    try:
        from isaaclab.tendons.parameter_loader import load_forrest_parameter_config
        # Load YAML parameters to print confirmation and handle fallback behavior
        forrest_params = load_forrest_parameter_config(args.parameters_file)
        print(f"Successfully loaded tendon parameters from: {args.parameters_file or 'default paths'}")
    except Exception as e:
        print(f"Warning: Failed to load YAML parameters ({e}). Falling back to defaults.")

    from isaaclab.tendons.models.analytic.visualization import (
        KinematicChainAnimator,
        configure_plot_style,
        load_jsonl,
    )
    from isaaclab.tendons.models.analytic.visualization.style import log

    configure_plot_style()

    all_data = load_jsonl(args.data)
    if not all_data:
        raise ValueError(f"No frames found in {args.data}")

    if args.stride < 1:
        raise ValueError(f"Stride must be at least 1, got {args.stride}")

    if args.stride > 1:
        all_data = all_data[::args.stride]

    save_path = args.save
    if args.record:
        outputs_dir = Path("outputs")
        outputs_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = str(outputs_dir / f"draw_tendon_actuation_{timestamp}.mp4")

    animator = KinematicChainAnimator(
        all_data,
        math.radians(args.alpha_2_deg),
        real_time=args.real_time and not save_path,
        data_fps=args.data_fps,
        verbose=args.verbose,
        single_plot=args.single_plot,
        show_debug_geometry=args.show_debug_geometry,
        show_debug_text=args.show_debug_text,
        validate_geometry=not args.no_validate,
    )

    if save_path:
        from matplotlib.animation import FFMpegWriter

        writer = FFMpegWriter(fps=args.fps, metadata=dict(artist="IsaacLab"))
        log(f"Saving animation to {save_path}")
        animator.anim.save(save_path, writer=writer)
        log(f"Animation saved to {save_path}")
    else:
        animator.show()


if __name__ == "__main__":
    main()
