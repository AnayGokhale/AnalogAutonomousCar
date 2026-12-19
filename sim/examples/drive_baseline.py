"""Smoke test: drive the test loop with the Phase 0 baseline and save a plot.

    python -m sim.examples.drive_baseline            # writes outputs/baseline_test_loop.png

Baseline from the plan:  steering = A * (R - L)  at constant speed.

Sign convention, worth checking against your own derivation:
- F1Tenth steering is positive = turn LEFT.
- Here L and R are DISTANCES (metres). More room on the left (L > R) should turn left, so in
  distance terms the law is  steering = A * (L - R)  with A > 0.
- On the real car the IR sensors output a voltage that RISES as the wall gets closer, so in
  voltage terms the same law becomes  steering = A * (V_R - V_L)  -> the plan's "A * (R - L)".
L is the mean of the 4 left sensors and R the mean of the 4 right ones. A and SPEED are
untuned placeholders: tuning A and recording scores is the next Phase 0 step.
"""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim import make_env, test_loop

A = 0.6          # rad of steering per metre of left/right imbalance (placeholder)
SPEED = 1.0      # m/s (placeholder)
MAX_STEPS = 6000  # 0.01 s per step -> 60 s


def baseline(dist: np.ndarray) -> float:
    right, left = dist[:4].mean(), dist[4:].mean()   # sensors are ordered right -> left
    return A * (left - right)


def main():
    track = test_loop()
    env = make_env(track)
    obs, _ = env.reset()
    poses, readings = [], []
    for step in range(MAX_STEPS):
        steer = baseline(obs)
        obs, _, terminated, truncated, info = env.step(np.array([[steer, SPEED]]))
        state = env.unwrapped.sim.agents[0].state
        poses.append((state[0], state[1], state[4]))
        readings.append(obs)
        if terminated or truncated:
            break
    crashed = bool(env.unwrapped.sim.collisions[0])
    laps = int(env.unwrapped.lap_counts[0])
    print(f"steps={step + 1}  sim_time={(step + 1) * 0.01:.1f}s  crashed={crashed}  laps={laps}")

    poses = np.array(poses)
    out = pathlib.Path("outputs"); out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 7))
    spec = track.spec
    h, w = track.occupancy_map.shape
    extent = [spec.origin[0], spec.origin[0] + w * spec.resolution, spec.origin[1], spec.origin[1] + h * spec.resolution]
    ax.imshow(track.occupancy_map, origin="lower", extent=extent, cmap="gray")
    ax.plot(poses[:, 0], poses[:, 1], "-", color="tab:blue", lw=1.5, label="car path")
    # draw the 8 sensor rays at a few points along the path
    for i in range(0, len(poses), max(len(poses) // 12, 1)):
        x, y, yaw = poses[i]
        for ang, d in zip(env.actual_angles_deg, readings[i]):
            a = yaw + np.deg2rad(ang)
            ax.plot([x, x + d * np.cos(a)], [y, y + d * np.sin(a)], color="tab:orange", lw=0.6)
    ax.set_title(f"Baseline A={A}, v={SPEED} m/s: crashed={crashed}, laps={laps}")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out / "baseline_test_loop.png", dpi=120)
    print("saved", out / "baseline_test_loop.png")


if __name__ == "__main__":
    main()
