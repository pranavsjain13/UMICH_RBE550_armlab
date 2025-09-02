#!/usr/bin/env python3
"""
Analyze cycles from /rx200/joint_states in a ROS 2 bag and plot one cycle.

Usage:
  python analyze_cycles.py --bag /path/to/ros2_bag_dir [--topic /rx200/joint_states]
                           [--ref-joint <name>] [--max-cycles 10]
                           [--smooth-win 5] [--out plot.png]

Dependencies:
  pip install rosbags matplotlib numpy

Recording hint:
  ros2 bag record /rx200/joint_states -o rx200_cycles

What this script does:
  1) Reads JointState messages from the bag (any ROS2 storage supported by rosbags).
  2) Builds time series for each joint.
  3) Picks a reference joint (largest variance or user-specified).
  4) Detects cycles by counting upward zero-crossings of the reference joint
     around its mid-level (min+max)/2 with positive slope, with de-noising.
  5) Reports the number of cycles (capped at --max-cycles).
  6) Plots all joint angles over time for ONE full cycle (between two successive
     cycle-start indices) and saves to an image.

Notes:
  - A “cycle” is detected on the reference joint as each up-crossing of the
    mid-level with positive slope; this is robust for periodic motions.
  - If your motion is not approximately periodic, adjust detection as needed.
"""

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

# rosbags high-level API works for rosbag2 (sqlite3/mcap) directories
from rosbags.highlevel import AnyReader


@dataclass
class JointSeries:
    t: List[float]
    y: List[float]


def smooth(y: np.ndarray, win: int) -> np.ndarray:
    if win is None or win <= 1:
        return y
    win = max(1, int(win))
    k = np.ones(win, dtype=float) / float(win)
    # 'same' preserves length; edges are handled by convolution semantics
    return np.convolve(y, k, mode='same')


def detect_cycles(times: np.ndarray, vals: np.ndarray, smooth_win: int = 5) -> List[int]:
    """
    Return indices (into times/vals) that mark the start of each cycle, defined as
    up-crossings of the mid-level with positive slope. A simple de-bounce filter
    suppresses spurious crossings.
    """
    y = smooth(vals, smooth_win)
    if len(y) < 3:
        return []

    mid = 0.5 * (np.nanmin(y) + np.nanmax(y))
    dy = np.diff(y)

    # candidate up-crossings: below mid -> above/equal mid, with positive slope
    up = np.where((y[:-1] < mid) & (y[1:] >= mid) & (dy > 0))[0] + 1
    if up.size == 0:
        return []

    # Debounce: enforce a minimum separation between cycle starts
    t = times
    if up.size >= 3:
        # initial estimate of period from raw candidates
        raw_periods = np.diff(t[up])
        med_period = np.median(raw_periods[raw_periods > 0]) if np.any(raw_periods > 0) else 0.0
        min_sep = 0.5 * med_period if med_period > 0 else 0.0
    else:
        min_sep = 0.0

    filtered = []
    last_t = -np.inf
    for idx in up:
        if (t[idx] - last_t) >= min_sep:
            filtered.append(idx)
            last_t = t[idx]
    return filtered


def load_joint_states(bag_path: str, topic: str) -> Tuple[List[str], Dict[str, JointSeries]]:
    """
    Returns:
      joint_names: list of discovered joint names (union across messages)
      series: dict name -> JointSeries(t, y)
    """
    series: Dict[str, JointSeries] = {}
    joint_names_union = set()

    with AnyReader([bag_path]) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if not conns:
            raise RuntimeError(f"No connections for topic '{topic}' found in bag: {bag_path}")

        for conn, ts, raw in reader.messages(connections=conns):
            # ts is in nanoseconds
            t = ts * 1e-9
            msg = reader.deserialize(raw, conn.msgtype)
            # JointState: name (list of strings), position (list of floats)
            names = list(msg.name)
            poss = list(msg.position)
            joint_names_union.update(names)
            for n, p in zip(names, poss):
                if n not in series:
                    series[n] = JointSeries([], [])
                series[n].t.append(t)
                series[n].y.append(float(p))

    # Convert to numpy arrays and sort by time (safety)
    for n, js in series.items():
        if len(js.t) > 1:
            order = np.argsort(js.t)
            series[n] = JointSeries(t=list(np.asarray(js.t)[order]),
                                    y=list(np.asarray(js.y)[order]))
    return sorted(joint_names_union), series


def pick_reference_joint(series: Dict[str, JointSeries], user_pick: str = None) -> str:
    if user_pick:
        if user_pick not in series:
            raise RuntimeError(f"Requested --ref-joint '{user_pick}' not found in bag.")
        return user_pick
    # pick joint with largest variance
    best_name, best_var = None, -np.inf
    for n, js in series.items():
        arr = np.asarray(js.y, dtype=float)
        if arr.size < 5:
            continue
        v = np.var(arr)
        if v > best_var:
            best_var = v
            best_name = n
    if best_name is None:
        # fall back to any joint
        best_name = next(iter(series.keys()))
    return best_name


def slice_one_cycle(times: np.ndarray, cycle_starts: List[int], which: int = 0) -> Tuple[slice, Tuple[int, int]]:
    """
    Return a slice spanning one full cycle (between cycle start k and k+1).
    """
    if len(cycle_starts) < 2:
        # not enough to slice; return full range
        return slice(0, len(times)), (0, len(times) - 1)
    k = max(0, min(which, len(cycle_starts) - 2))
    i0 = cycle_starts[k]
    i1 = cycle_starts[k + 1]
    return slice(i0, i1), (i0, i1)


def main():
    ap = argparse.ArgumentParser(description="Count cycles from /rx200/joint_states and plot one cycle.")
    ap.add_argument("--bag", required=True, help="Path to ros2 bag directory (containing metadata.yaml).")
    ap.add_argument("--topic", default="/rx200/joint_states", help="JointState topic name.")
    ap.add_argument("--ref-joint", default=None, help="Reference joint name for cycle detection.")
    ap.add_argument("--smooth-win", type=int, default=5, help="Moving-average window (samples) for detection.")
    ap.add_argument("--max-cycles", type=int, default=10, help="Report up to this many cycles.")
    ap.add_argument("--out", default="joint_angles_one_cycle.png", help="Output plot filename.")
    args = ap.parse_args()

    if not os.path.exists(args.bag):
        raise FileNotFoundError(f"Bag path not found: {args.bag}")

    joint_names, series = load_joint_states(args.bag, args.topic)
    ref_joint = pick_reference_joint(series, args.ref_joint)
    ref = series[ref_joint]
    t = np.asarray(ref.t, dtype=float)
    y = np.asarray(ref.y, dtype=float)

    if t.size < 3:
        raise RuntimeError("Not enough JointState samples to detect cycles.")

    cycle_starts = detect_cycles(t, y, smooth_win=args.smooth_win)
    n_cycles = len(cycle_starts)
    reported = min(n_cycles, args.max_cycles)

    print(f"[INFO] Reference joint: {ref_joint}")
    print(f"[INFO] Detected cycles: {n_cycles} (reporting up to {args.max_cycles} -> {reported})")

    if n_cycles >= 2:
        periods = np.diff(t[cycle_starts])
        print(f"[INFO] Cycle period stats (s) — mean: {periods.mean():.4f}, median: {np.median(periods):.4f}, "
              f"min: {periods.min():.4f}, max: {periods.max():.4f}")
    else:
        print("[WARN] Fewer than 2 cycle starts detected — plotting the full time range.")

    # Select ONE cycle window
    sl, (i0, i1) = slice_one_cycle(t, cycle_starts, which=0)
    t0 = t[sl][0] if t[sl].size else t[0]
    dt = (t[sl] - t0) if t[sl].size else (t - t0)

    # Plot all joints over that window
    plt.figure(figsize=(9, 5.5))
    for name in joint_names:
        js = series.get(name)
        if js is None or len(js.t) == 0:
            continue
        # Restrict to slice by time bounds
        arr_t = np.asarray(js.t)
        arr_y = np.asarray(js.y)
        if t[sl].size:
            mask = (arr_t >= t[i0]) & (arr_t <= t[i1])
            tt = arr_t[mask] - t0
            yy = arr_y[mask]
        else:
            tt = arr_t - t0
            yy = arr_y
        if tt.size > 1:
            plt.plot(tt, yy, label=name)

    ttl = "Joint angles over one cycle" if len(cycle_starts) >= 2 else "Joint angles (full recording)"
    plt.title(ttl)
    plt.xlabel("Time (s) from cycle start")
    plt.ylabel("Joint angle (rad)")
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f"[OK] Saved plot: {args.out}")

    # Final “report” line (as many cycles as you can do, capped at max-cycles)
    print(f"[REPORT] Cycles (capped): {reported}")


if __name__ == "__main__":
    main()
