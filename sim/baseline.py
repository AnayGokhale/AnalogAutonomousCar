"""Phase 0 baseline controller and the code that runs and scores one episode.

Baseline from the plan:  steering = A * (L - R)  at constant speed.

Sign convention, worth checking against your own derivation:
- F1Tenth steering is positive = turn LEFT.
- Here L and R are DISTANCES (metres). More room on the left (L > R) should turn left, so in
  distance terms the law is  steering = A * (L - R)  with A > 0.
- On the real car the IR sensors output a voltage that RISES as the wall gets closer, so in
  voltage terms the same law becomes  steering = A * (V_R - V_L)  -> the plan's "A * (R - L)".
L is the mean of the 4 left sensors and R the mean of the 4 right ones.

`run_episode` drives one episode and returns an `EpisodeResult` with the scores the sweep needs:
crashed, laps, lap time, closest distance to a wall, how much the steering weaves, and how often
the steering hit its end stop. `save_run` writes one run to its OWN folder so nothing is overwritten.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from .env import make_env
from .tracks import test_loop

DT = 0.01                # F1Tenth physics step, seconds
STEER_LIMIT = 0.4189     # F1Tenth default s_max, rad (about 24 deg)


def baseline_steering(dist: np.ndarray, A: float) -> float:
    right, left = dist[:4].mean(), dist[4:].mean()   # sensors are ordered right -> left
    return A * (left - right)


# ----------------------------------------------------------------------------------------------
# Track helpers: distance to the nearest wall, and progress along the centreline
# ----------------------------------------------------------------------------------------------
class TrackGeometry:
    """Precomputed lookups for one track, so scoring an episode is cheap."""

    def __init__(self, track):
        spec = track.spec
        self.res = spec.resolution
        self.origin = np.array(spec.origin[:2], dtype=float)
        free = track.occupancy_map > 127
        # Distance (metres) from every free pixel to the nearest wall pixel.
        self.wall_dist = ndimage.distance_transform_edt(free) * self.res
        cx = np.asarray(track.centerline.xs, dtype=float)
        cy = np.asarray(track.centerline.ys, dtype=float)
        self.center = np.stack([cx, cy], axis=1)
        seg = np.linalg.norm(np.diff(np.vstack([self.center, self.center[:1]]), axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])    # arc length at each centre point
        self.lap_length = float(seg.sum())

    def wall_distance(self, x: float, y: float) -> float:
        """Car centre to nearest wall, metres (bilinear lookup in the distance map)."""
        col = (x - self.origin[0]) / self.res - 0.5
        row = (y - self.origin[1]) / self.res - 0.5
        return float(ndimage.map_coordinates(self.wall_dist, [[row], [col]], order=1, mode="nearest")[0])

    def arc_length(self, x: float, y: float) -> float:
        i = np.argmin(np.sum((self.center - (x, y)) ** 2, axis=1))
        return float(self.s[i])


def weave_rms(yaw: np.ndarray, window_s: float = 1.0) -> float:
    """How much the car wiggles, in rad/s.

    Take the yaw rate (how fast the heading turns), subtract its moving average over `window_s`
    so the slow, steady turning through a corner drops out, and return the RMS of what is left.
    A car that tracks smoothly scores near 0; a car that zig-zags down a straight scores high.

    Why not the steering signal itself: F1Tenth's steering servo is bang-bang (it always turns
    the wheels at its full 3.2 rad/s towards the command), and sensor noise makes the command
    jitter every step, so both are noisy in ways that say little about the car's actual path.
    """
    if len(yaw) < 3:
        return 0.0
    rate = np.diff(np.unwrap(yaw)) / DT
    n = max(int(round(window_s / DT)), 1)
    if len(rate) <= n:
        return float(np.sqrt(np.mean((rate - rate.mean()) ** 2)))
    smooth = np.convolve(rate, np.ones(n) / n, mode="same")
    edge = n // 2
    return float(np.sqrt(np.mean((rate - smooth)[edge:len(rate) - edge] ** 2)))


# ----------------------------------------------------------------------------------------------
# One episode
# ----------------------------------------------------------------------------------------------
@dataclasses.dataclass
class EpisodeResult:
    A: float
    speed: float
    noise_std: float
    seed: int
    crashed: bool
    laps_completed: int
    lap_times_s: list            # time of each completed lap, seconds
    progress_laps: float         # how far round the track it got (1.0 = one lap), counts crashed runs too
    sim_time_s: float
    min_wall_dist_m: float       # car CENTRE to nearest wall; car half-width is 0.155 m
    mean_wall_dist_m: float
    weave_rms: float             # rad/s, the "weave" score: RMS of the car's yaw rate after removing its 1 s average
    steer_saturated_frac: float  # fraction of steps where |A*(L-R)| exceeded the steering limit
    # Traces for plotting (not written to the CSV)
    poses: np.ndarray = dataclasses.field(repr=False, default=None)
    readings: np.ndarray = dataclasses.field(repr=False, default=None)
    steer_cmd: np.ndarray = dataclasses.field(repr=False, default=None)
    steer_actual: np.ndarray = dataclasses.field(repr=False, default=None)

    def scores(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("poses", "readings", "steer_cmd", "steer_actual"):
            d.pop(k)
        d["first_lap_time_s"] = self.lap_times_s[0] if self.lap_times_s else None
        return d


def run_episode(A: float, speed: float = 1.0, track=None, max_time_s: float = 60.0, max_laps: int = 2,
                noise_std: float = 0.0, seed: int = 0, env=None, geometry: TrackGeometry | None = None) -> EpisodeResult:
    """Drive one episode with the baseline and score it.

    noise_std : extra Gaussian noise (metres) added to each of the 8 distances before the
        controller sees them, on top of F1Tenth's own 1 cm lidar noise. A first stand-in for the
        Phase 1 IR noise model.
    seed : seeds both F1Tenth's lidar noise and our extra noise, so a run can be repeated exactly.
    Pass `env` and `geometry` to reuse them across many runs on the same track (the sweep does).
    """
    track = track if track is not None else test_loop()
    env = env if env is not None else make_env(track)
    geometry = geometry if geometry is not None else TrackGeometry(track)
    rng = np.random.default_rng(seed)
    max_range = env.max_range_m

    # F1Tenth re-creates each car's lidar-noise generator from the car's own `seed` on every reset
    # (the seed passed to env.reset does not reach it), so set that too, or every episode would
    # get the exact same 1 cm lidar noise.
    for agent in env.unwrapped.sim.agents:
        agent.seed = seed
    obs, _ = env.reset(seed=seed)
    poses, readings, steers, wheels, wall_d = [], [], [], [], []
    s_prev = None
    progress = 0.0            # metres travelled along the centreline, unwrapped
    lap_times = []
    max_steps = int(round(max_time_s / DT))
    for step in range(max_steps):
        if noise_std > 0:
            obs = np.clip(obs + rng.normal(0.0, noise_std, size=obs.shape), 0.0, max_range)
        steer = baseline_steering(obs, A)
        obs_next, _, terminated, truncated, _ = env.step(np.array([[steer, speed]]))
        x, y, wheel, _, yaw = env.unwrapped.sim.agents[0].state[:5]
        poses.append((x, y, yaw)); readings.append(obs); steers.append(steer); wheels.append(wheel)
        wall_d.append(geometry.wall_distance(x, y))

        s = geometry.arc_length(x, y)
        if s_prev is not None:
            ds = s - s_prev
            ds -= geometry.lap_length * np.round(ds / geometry.lap_length)    # unwrap across the start line
            progress += ds
        s_prev = s
        if progress >= geometry.lap_length * (len(lap_times) + 1):
            lap_times.append((step + 1) * DT)

        obs = obs_next
        crashed = bool(env.unwrapped.sim.collisions[0])
        if crashed or len(lap_times) >= max_laps:
            break

    steers, wheels = np.array(steers), np.array(wheels)
    poses = np.array(poses)
    weave = weave_rms(poses[:, 2])
    return EpisodeResult(
        A=float(A), speed=float(speed), noise_std=float(noise_std), seed=int(seed),
        crashed=crashed, laps_completed=len(lap_times), lap_times_s=[round(t, 2) for t in lap_times],
        progress_laps=round(progress / geometry.lap_length, 3), sim_time_s=round((step + 1) * DT, 2),
        min_wall_dist_m=round(float(np.min(wall_d)), 4), mean_wall_dist_m=round(float(np.mean(wall_d)), 4),
        weave_rms=round(weave, 3),
        steer_saturated_frac=round(float(np.mean(np.abs(steers) > STEER_LIMIT)), 3),
        poses=poses, readings=np.array(readings), steer_cmd=steers, steer_actual=wheels,
    )


# ----------------------------------------------------------------------------------------------
# Plotting and saving
# ----------------------------------------------------------------------------------------------
def plot_path(result: EpisodeResult, track, sensor_angles_deg, path: pathlib.Path):
    fig, ax = plt.subplots(figsize=(6, 7))
    spec = track.spec
    h, w = track.occupancy_map.shape
    extent = [spec.origin[0], spec.origin[0] + w * spec.resolution, spec.origin[1], spec.origin[1] + h * spec.resolution]
    ax.imshow(track.occupancy_map, origin="lower", extent=extent, cmap="gray")
    poses = result.poses
    ax.plot(poses[:, 0], poses[:, 1], "-", color="tab:blue", lw=1.5, label="car path")
    for i in range(0, len(poses), max(len(poses) // 12, 1)):     # sensor rays at a few points
        x, y, yaw = poses[i]
        for ang, d in zip(sensor_angles_deg, result.readings[i]):
            a = yaw + np.deg2rad(ang)
            ax.plot([x, x + d * np.cos(a)], [y, y + d * np.sin(a)], color="tab:orange", lw=0.6)
    if result.crashed:
        ax.plot(poses[-1, 0], poses[-1, 1], "rx", ms=12, mew=3, label="crash")
    lap = f", lap {result.lap_times_s[0]:.1f}s" if result.lap_times_s else ""
    ax.set_title(f"A={result.A:g}, v={result.speed:g} m/s, noise={result.noise_std:g} m, seed={result.seed}\n"
                 f"crashed={result.crashed}, laps={result.laps_completed}{lap}, "
                 f"closest wall={result.min_wall_dist_m:.2f} m")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def timestamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def unique_dir(parent: pathlib.Path, name: str) -> pathlib.Path:
    """parent/name, or parent/name_2, name_3 ... if it already exists. Never reuses a folder."""
    parent.mkdir(parents=True, exist_ok=True)
    d, n = parent / name, 2
    while d.exists():
        d, n = parent / f"{name}_{n}", n + 1
    d.mkdir()
    return d


def run_tag(result: EpisodeResult) -> str:
    return f"A{result.A:.2f}_v{result.speed:g}_n{result.noise_std:g}_s{result.seed}"


def save_run(result: EpisodeResult, track, sensor_angles_deg, out_dir: pathlib.Path):
    """Write path.png, scores.json and trace.npz for one run into out_dir."""
    plot_path(result, track, sensor_angles_deg, out_dir / "path.png")
    (out_dir / "scores.json").write_text(json.dumps(result.scores(), indent=2))
    np.savez_compressed(out_dir / "trace.npz", poses=result.poses, readings=result.readings, steer_cmd=result.steer_cmd,
                        steer_actual=result.steer_actual)
