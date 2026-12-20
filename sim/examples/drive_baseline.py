"""Drive the test loop once with the Phase 0 baseline  steering = A * (L - R)  and save the result.

    python -m sim.examples.drive_baseline                       # A=0.6, v=1 m/s
    python -m sim.examples.drive_baseline --A 1.6 --speed 1.5   # try other values
    python -m sim.examples.drive_baseline --A 1.6 --noise 0.03 --seed 4

Every run gets its own folder, so nothing is overwritten:
    outputs/runs/<date-time>_A1.60_v1_n0_s0/  path.png  scores.json  trace.npz

The controller and the scoring live in sim/baseline.py. To try many values of A at once, use
sim/examples/sweep_gain.py.
"""
from __future__ import annotations

import argparse
import pathlib

from sim import make_env, test_loop
from sim.baseline import TrackGeometry, run_episode, run_tag, save_run, timestamp, unique_dir


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--A", type=float, default=0.6, help="steering gain, rad per metre of L-R imbalance")
    p.add_argument("--speed", type=float, default=1.0, help="constant speed, m/s")
    p.add_argument("--noise", type=float, default=0.0, help="extra Gaussian sensor noise, metres")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-time", type=float, default=60.0, help="seconds of sim time before giving up")
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("outputs/runs"))
    args = p.parse_args()

    track = test_loop()
    env = make_env(track)
    result = run_episode(args.A, args.speed, track=track, env=env, geometry=TrackGeometry(track),
                         max_time_s=args.max_time, noise_std=args.noise, seed=args.seed)
    out_dir = unique_dir(args.out, f"{timestamp()}_{run_tag(result)}")
    save_run(result, track, env.actual_angles_deg, out_dir)
    for k, v in result.scores().items():
        print(f"  {k:22s} {v}")
    print("saved", out_dir)


if __name__ == "__main__":
    main()
