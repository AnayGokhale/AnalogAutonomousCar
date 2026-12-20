"""Sweep the baseline steering gain A and score every run.

    python -m sim.examples.sweep_gain                                   # A = 0.2, 0.4 ... 4.0 at 1 m/s
    python -m sim.examples.sweep_gain --a-min 0.2 --a-max 4 --a-step 0.1
    python -m sim.examples.sweep_gain --speeds 1 1.5 2                  # one band per speed
    python -m sim.examples.sweep_gain --noise 0.03 --seeds 5            # 5 noisy repeats of each A

Each sweep gets its own folder, so nothing is overwritten:

    outputs/sweeps/<date-time>/
        config.json      the exact arguments, so the sweep can be rerun
        results.csv      one row per run: crashed, laps, lap time, closest wall, weave, saturation
        summary.png      scores against A, one line per speed
        runs/<A, speed, noise, seed>/  path.png  scores.json  trace.npz   (one folder per run)

What to look for: a band of A where every run finishes. Too low and the car runs wide into the
outside wall on corners; too high and the car zig-zags (watch weave_rms and
steer_saturated_frac climb). The middle of the band, rechecked with --noise,
is the score the neural network has to beat.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CSV_COLUMNS = ["A", "speed", "noise_std", "seed", "crashed", "laps_completed", "first_lap_time_s", "progress_laps",
               "sim_time_s", "min_wall_dist_m", "mean_wall_dist_m", "weave_rms", "steer_saturated_frac", "run_dir"]

# Each worker process builds its own env once and reuses it for all its runs.
_worker = {}


def _init_worker():
    from sim import make_env, test_loop
    from sim.baseline import TrackGeometry
    track = test_loop()
    _worker.update(track=track, env=make_env(track), geometry=TrackGeometry(track))


def _run_one(job):
    from sim.baseline import run_episode, run_tag, save_run
    A, speed, noise, seed, max_time, max_laps, runs_dir = job
    w = _worker
    result = run_episode(A, speed, track=w["track"], env=w["env"], geometry=w["geometry"],
                         max_time_s=max_time, max_laps=max_laps, noise_std=noise, seed=seed)
    run_dir = pathlib.Path(runs_dir) / run_tag(result)
    run_dir.mkdir()
    save_run(result, w["track"], w["env"].actual_angles_deg, run_dir)
    row = result.scores()
    row["run_dir"] = str(run_dir.relative_to(pathlib.Path(runs_dir).parent))
    return row


def plot_summary(rows, path: pathlib.Path, title: str):
    """Four panels against A, one line per speed. With several seeds, each point is the mean."""
    speeds = sorted({r["speed"] for r in rows})
    fig, axes = plt.subplots(4, 1, figsize=(8, 11), sharex=True)
    for v in speeds:
        sub = [r for r in rows if r["speed"] == v]
        As = sorted({r["A"] for r in sub})
        by_a = {a: [r for r in sub if r["A"] == a] for a in As}
        finish = [np.mean([r["laps_completed"] >= 1 and not r["crashed"] for r in by_a[a]]) for a in As]
        laps = [np.nanmean([r["first_lap_time_s"] if r["first_lap_time_s"] is not None else np.nan for r in by_a[a]])
                if any(r["first_lap_time_s"] for r in by_a[a]) else np.nan for a in As]
        wall = [np.mean([r["min_wall_dist_m"] for r in by_a[a]]) for a in As]
        weave = [np.mean([r["weave_rms"] for r in by_a[a]]) for a in As]
        kw = dict(marker="o", ms=4, label=f"{v:g} m/s")
        axes[0].plot(As, finish, **kw)
        axes[1].plot(As, laps, **kw)
        axes[2].plot(As, wall, **kw)
        axes[3].plot(As, weave, **kw)
    axes[0].set_ylabel("fraction of runs\nwith no crash"); axes[0].set_ylim(-0.05, 1.05)
    axes[1].set_ylabel("first lap time (s)")
    axes[2].set_ylabel("closest wall (m)\ncar centre")
    axes[2].axhline(0.155, color="gray", ls="--", lw=1); axes[2].text(axes[2].get_xlim()[0], 0.16, " car half-width", color="gray", fontsize=8)
    axes[3].set_ylabel("weave: wiggle in\nyaw rate (rad/s)")
    axes[3].set_xlabel("steering gain A (rad per metre of L-R imbalance)")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(title="speed"); axes[0].set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a-min", type=float, default=0.2)
    p.add_argument("--a-max", type=float, default=4.0)
    p.add_argument("--a-step", type=float, default=0.2)
    p.add_argument("--speeds", type=float, nargs="+", default=[1.0], help="m/s, one sweep line per speed")
    p.add_argument("--noise", type=float, default=0.0, help="extra Gaussian sensor noise, metres")
    p.add_argument("--seeds", type=int, default=1, help="repeats of each (A, speed), run with seeds 0..N-1 so each repeat gets different random sensor noise")
    p.add_argument("--laps", type=int, default=2, help="stop a run after this many laps")
    p.add_argument("--workers", type=int, default=max(os.cpu_count() - 1, 1))
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("outputs/sweeps"))
    args = p.parse_args()

    from sim import test_loop
    from sim.baseline import TrackGeometry, timestamp, unique_dir
    lap_length = TrackGeometry(test_loop()).lap_length

    A_values = np.round(np.arange(args.a_min, args.a_max + args.a_step / 2, args.a_step), 4)
    sweep_dir = unique_dir(args.out, timestamp())
    runs_dir = sweep_dir / "runs"; runs_dir.mkdir()
    (sweep_dir / "config.json").write_text(json.dumps({**vars(args), "out": str(args.out),
                                                        "A_values": A_values.tolist(), "lap_length_m": lap_length}, indent=2))
    jobs = []
    for v in args.speeds:
        max_time = 1.3 * args.laps * lap_length / v      # 30% slack over driving the centreline
        for A in A_values:
            for seed in range(args.seeds):
                jobs.append((float(A), v, args.noise, seed, max_time, args.laps, str(runs_dir)))
    print(f"{len(jobs)} runs ({len(A_values)} values of A x {len(args.speeds)} speeds x {args.seeds} seeds) "
          f"on {args.workers} processes -> {sweep_dir}")

    rows = []
    with mp.Pool(args.workers, initializer=_init_worker) as pool:
        for row in pool.imap(_run_one, jobs):
            rows.append(row)
            lap = f"{row['first_lap_time_s']:.1f}s" if row["first_lap_time_s"] else "  -  "
            print(f"  A={row['A']:5.2f} v={row['speed']:g} seed={row['seed']}  crashed={row['crashed']!s:5}  "
                  f"laps={row['laps_completed']}  lap={lap}  closest={row['min_wall_dist_m']:.2f} m  "
                  f"weave={row['weave_rms']:.2f}  sat={row['steer_saturated_frac']:.2f}", flush=True)

    with open(sweep_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    title = f"Baseline gain sweep, test loop, noise={args.noise:g} m, {args.seeds} seed(s)"
    plot_summary(rows, sweep_dir / "summary.png", title)

    for v in args.speeds:
        ok = sorted({r["A"] for r in rows if r["speed"] == v} -
                    {r["A"] for r in rows if r["speed"] == v and (r["crashed"] or r["laps_completed"] < args.laps)})
        print(f"speed {v:g} m/s: A values where every run finished {args.laps} laps: "
              f"{', '.join(f'{a:g}' for a in ok) if ok else 'none'}")
    print("saved", sweep_dir)


if __name__ == "__main__":
    main()
