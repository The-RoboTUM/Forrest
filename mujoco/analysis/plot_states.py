#!/usr/bin/env python3
import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib
# Use Agg backend for headless plotting
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# analytic tendon model (isaaclab.tendons) from the IsaacNext checkout next to this repo
from forrest_mujoco.tendons.analytic import isaaclab_tendons  # noqa: E402

isaaclab_tendons()
import isaaclab.tendons.models.analytic.indices as tids

# Joint names corresponding to the 5 tendon model joint inputs for left and right legs
joint_names_left = [
    "l3f_femorotibial_front",  # J3
    "l4f_intertarsal_front",  # J4
    "l5_metatarsophalangeal", # J5
    "l6_interphalangeal",     # J6
    "l8_knee_flexor",         # J8
]

joint_names_right = [
    "r3f_femorotibial_front",  # J3
    "r4f_intertarsal_front",  # J4
    "r5_metatarsophalangeal", # J5
    "r6_interphalangeal",     # J6
    "r8_knee_flexor",         # J8
]


def load_jsonl(path: Path):
    data = []
    if not path.exists():
        print(f"Warning: File not found {path}")
        return data
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def plot_states(ax, states, title, max_length):
    """Plot state transitions over time."""
    state_to_numeric = {"a": 0, "b": 1, "c": 2, "d": 3, "s": 4}
    timesteps = np.arange(len(states))
    numeric_states = [state_to_numeric.get(state[0], -1) for state in states]
    ax.plot(
        timesteps,
        numeric_states,
        linewidth=1,
        marker="o",
        markersize=3,
        alpha=0.7,
    )
    ax.set_xlabel("Timestep")
    ax.set_ylabel("State")
    ax.set_title(title)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_yticklabels(["a", "b", "c", "d", "s"])
    ax.set_xlim(0, max_length - 1)
    ax.grid(True, alpha=0.3)


def plot_state_changes(ax, states, title, max_length):
    """Plot state change events."""
    state_changes = [0] + [1 if states[i] != states[i - 1] else 0 for i in range(1, len(states))]
    change_indices = [i for i, change in enumerate(state_changes) if change == 1]
    ax.scatter(
        change_indices,
        [1] * len(change_indices),
        color="red",
        s=50,
        label="State Transitions",
    )
    ax.set_xlabel("Timestep")
    ax.set_ylabel("State Transition")
    ax.set_title(title)
    ax.set_ylim([0, 2])
    ax.set_xlim(0, max_length - 1)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    return sum(state_changes)


def plot_lengths(ax, lengths, title, max_length):
    """Plot lengths over time."""
    timesteps_lengths = np.arange(len(lengths))
    ax.plot(timesteps_lengths, lengths, linewidth=1, color="green", alpha=0.7)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Length")
    ax.set_title(title)
    ax.set_xlim(0, max_length - 1)
    ax.grid(True, alpha=0.3)


def plot_joint_angles(ax, joint_positions, joint_names, title, max_length):
    """Plot joint angles over time."""
    joint_indices = [
        tids.I_JOINT_3,
        tids.I_JOINT_4,
        tids.I_JOINT_5,
        tids.I_JOINT_6,
        tids.I_JOINT_8,
    ]
    joint_angles = [[x[idx] for x in joint_positions] for idx in joint_indices]
    for i in range(len(joint_names)):
        ax.plot(
            range(len(joint_angles[i])),
            joint_angles[i],
            label=joint_names[i].split("_")[-2] if "_" in joint_names[i] else joint_names[i],
            linewidth=1,
            alpha=0.7,
        )
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Joint Angle")
    ax.set_title(title)
    ax.set_xlim(0, max_length - 1)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)


def plot_thetas(ax, thetas, joint_names, title, max_length):
    """Plot thetas over time."""
    theta_indices = [
        tids.I_THETA_GST_3,
        tids.I_THETA_GST_4,
        tids.I_THETA_GST_5,
        tids.I_THETA_ALL_6,
        tids.I_THETA_KFT_8,
    ]
    thetas_values = [[x[idx] for x in thetas] for idx in theta_indices]
    for i in range(len(joint_names)):
        ax.plot(
            range(len(thetas_values[i])),
            thetas_values[i],
            label=joint_names[i].split("_")[-2] if "_" in joint_names[i] else joint_names[i],
            linewidth=1,
            alpha=0.7,
        )
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Theta")
    ax.set_title(title)
    ax.set_xlim(0, max_length - 1)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)


def plot_torques(ax, torques, joint_names, title, max_length):
    """Plot torques over time for each joint."""
    torque_indices = [
        tids.I_JOINT_3,
        tids.I_JOINT_4,
        tids.I_JOINT_5,
        tids.I_JOINT_6,
        tids.I_JOINT_8,
    ]
    torque_values = [[x[idx] for x in torques] for idx in torque_indices]
    for i in range(len(joint_names)):
        ax.plot(
            range(len(torque_values[i])),
            torque_values[i],
            label=joint_names[i].split("_")[-2] if "_" in joint_names[i] else joint_names[i],
            linewidth=1,
            alpha=0.7,
        )
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Torque [Nm]")
    ax.set_title(title)
    ax.set_xlim(0, max_length - 1)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)


def main():
    parser = argparse.ArgumentParser(description="Plot Forrest MuJoCo Tendon Simulation Debug State")
    parser.add_argument("--input-file-name", type=str, default="gst_data", help="Filename of JSONL data files")
    parser.add_argument("--plot-file-name", type=str, default="states_gst_plot.png", help="Filename of output plot")
    args = parser.parse_args()

    input_dir = Path("outputs")
    left_path = input_dir / f"{args.input_file_name}_left.jsonl"
    right_path = input_dir / f"{args.input_file_name}_right.jsonl"

    print(f"Loading data from: {left_path} and {right_path}")
    all_data_left = load_jsonl(left_path)
    all_data_right = load_jsonl(right_path)

    if not all_data_left and not all_data_right:
        print("Error: No data loaded. Make sure the simulation was run with --debug.")
        return

    # Extract individual data arrays from loaded data
    states_left = [d.get("state", "s") for d in all_data_left]
    states_right = [d.get("state", "s") for d in all_data_right]

    joint_positions_left = [d.get("joint_pos", [0.0]*5) for d in all_data_left]
    joint_positions_right = [d.get("joint_pos", [0.0]*5) for d in all_data_right]

    lengths_left = [d.get("delta_l", 0.0) for d in all_data_left]
    lengths_right = [d.get("delta_l", 0.0) for d in all_data_right]

    thetas_left = [d.get("thetas", [0.0]*5) for d in all_data_left]
    thetas_right = [d.get("thetas", [0.0]*5) for d in all_data_right]

    torques_left = [d.get("tendon_torques", [0.0]*5) for d in all_data_left]
    torques_right = [d.get("tendon_torques", [0.0]*5) for d in all_data_right]

    # Create figure with subplots (6 rows for each metric, 2 columns for left/right)
    fig, axes = plt.subplots(6, 2, figsize=(16, 20))

    # Determine the maximum x-axis length across all data
    max_length = max(
        len(states_left),
        len(states_right),
        len(lengths_left),
        len(lengths_right),
        len(joint_positions_left),
        len(joint_positions_right),
        len(thetas_left),
        len(thetas_right),
        len(torques_left),
        len(torques_right),
    )

    # Row 0: States (Left and Right)
    plot_states(axes[0, 0], states_left, "State Transitions Over Time - LEFT", max_length)
    plot_states(axes[0, 1], states_right, "State Transitions Over Time - RIGHT", max_length)

    # Row 1: State Changes (Left and Right)
    n_transitions_left = plot_state_changes(axes[1, 0], states_left, "State Transition Events - LEFT", max_length)
    n_transitions_right = plot_state_changes(axes[1, 1], states_right, "State Transition Events - RIGHT", max_length)

    # Row 2: Lengths (Left and Right)
    plot_lengths(axes[2, 0], lengths_left, "GST Delta Lengths Over Time - LEFT", max_length)
    plot_lengths(axes[2, 1], lengths_right, "GST Delta Lengths Over Time - RIGHT", max_length)

    # Row 3: Joint Angles (Left and Right)
    plot_joint_angles(
        axes[3, 0],
        joint_positions_left,
        joint_names_left,
        "Joint Angles Over Time - LEFT",
        max_length,
    )
    plot_joint_angles(
        axes[3, 1],
        joint_positions_right,
        joint_names_right,
        "Joint Angles Over Time - RIGHT",
        max_length,
    )

    # Row 4: Thetas (Left and Right)
    plot_thetas(axes[4, 0], thetas_left, joint_names_left, "Thetas Over Time - LEFT", max_length)
    plot_thetas(axes[4, 1], thetas_right, joint_names_right, "Thetas Over Time - RIGHT", max_length)

    # Row 5: Torques (Left and Right)
    plot_torques(axes[5, 0], torques_left, joint_names_left, "Torques Over Time - LEFT", max_length)
    plot_torques(
        axes[5, 1],
        torques_right,
        joint_names_right,
        "Torques Over Time - RIGHT",
        max_length,
    )

    plt.tight_layout()
    output_plot_path = input_dir / f"{args.input_file_name}_plot.png"
    plt.savefig(output_plot_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {output_plot_path}")

    # Print statistics for both legs
    for side, states in [("LEFT", states_left), ("RIGHT", states_right)]:
        print(f"\n=== {side} LEG ===")
        print(f"Total timesteps: {len(states)}")
        print("State distribution:")
        for state in ["a", "b", "c", "d", "s"]:
            count = states.count(state)
            print(f"  {state}: {count} ({100 * count / max(1, len(states)):.1f}%)")

    print(f"\nNumber of state transitions - LEFT: {n_transitions_left}")
    print(f"Number of state transitions - RIGHT: {n_transitions_right}")


if __name__ == "__main__":
    main()
