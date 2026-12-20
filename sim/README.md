# sim/

## Phase 0: F1Tenth Gym with 8 IR-style beams

**Which F1Tenth Gym.** The `v1.0.0` branch at commit `5a301bd` (pinned in `pyproject.toml`). It uses the
maintained `gymnasium` API and installs on current Python. The older `main` branch needs `gym==0.19` and
`numpy<=1.22`, which no longer install cleanly on Python 3.11+.

**Files**

| File | What it does |
|------|--------------|
| `sensors.py` | `IRSensorObservation`: picks 8 beams out of the 1080-beam lidar and clips them to the sensor's max range |
| `tracks.py` | `corridor_track()`: draws our own map (a corridor of given width around waypoints). `test_loop()`: a small loop with left and right 90° turns |
| `env.py` | `make_env(track)`: one car, observation = 8 distances in metres |
| `baseline.py` | The Phase 0 baseline `steering = A*(L-R)`, `run_episode()` that drives and scores one run, and saving helpers |
| `examples/drive_baseline.py` | One run at a chosen `--A`, `--speed`, `--noise`, `--seed`. Saved to its own folder under `outputs/runs/` |
| `examples/sweep_gain.py` | Sweeps A (and optionally several speeds and noisy seeds). Writes `results.csv`, `summary.png` and one folder per run under `outputs/sweeps/<date-time>/` |

**The 8 beams.** Sensor angles are ±90°, ±55°, ±25°, ±8° (PLAN.md section 2.2), ordered right to left:
index 0 is the 90° right sensor and index 7 is the 90° left sensor. F1Tenth's lidar has beams about 0.25°
apart, so each sensor snaps to the nearest beam (`env.actual_angles_deg` shows where they really point).
Distances are clipped at 1.5 m (GP2Y0A60SZ range). `cone_deg` lets a sensor average a few neighbouring rays.

**Conventions.** Angles: 0 = straight ahead, positive = left. Steering: positive = left. Action is
`np.array([[steering_rad, speed_mps]])`. The car is F1Tenth's 1/10-scale default for now.

**Scores each run records** (`scores.json` per run, `results.csv` per sweep):

| Score | Meaning |
|-------|---------|
| `crashed`, `laps_completed` | Did it hit a wall; how many full laps (a run stops after 2 laps by default) |
| `first_lap_time_s`, `progress_laps` | Lap time, and how far round it got (counts crashed runs too). Measured along the centreline, not with F1Tenth's own start-line check |
| `min_wall_dist_m`, `mean_wall_dist_m` | Car **centre** to the nearest wall. The car is 0.31 m wide and 0.58 m long, so a corner of the body can touch the wall while the centre is still about 0.2 m away |
| `weave_rms` | How much the car zig-zags: RMS of the yaw rate after removing its 1 s moving average, so steady cornering scores 0 |
| `steer_saturated_frac` | Fraction of steps where `A*(L-R)` asked for more than the 24° steering limit. On the analog board this is the output op-amp hitting its rail |

F1Tenth's steering servo is bang-bang: it always turns the wheels at its full 3.2 rad/s towards the command.
That is why weave is measured from the car's heading and not from the wheel angle.

**Known simplifications, all Phase 1 work:**
- All 8 sensors sit at the car's centre point, not spread along the front bumper.
- Output is distance, not the IR voltage curve. No fold-back below minimum range, latency, part-to-part spread.
- Noise is F1Tenth's built-in 1 cm Gaussian.
- One hand-made loop instead of random mazes. Corridor width (1.2 m) is a guess sized for the 1/10 car's
  turning radius (about 0.75 m); the real box maze width depends on the car we pick.
