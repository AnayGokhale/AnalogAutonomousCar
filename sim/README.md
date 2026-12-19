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
| `examples/drive_baseline.py` | Drives the test loop with `steering = A*(L-R)` and saves a plot |

**The 8 beams.** Sensor angles are ±90°, ±55°, ±25°, ±8° (PLAN.md section 2.2), ordered right to left:
index 0 is the 90° right sensor and index 7 is the 90° left sensor. F1Tenth's lidar has beams about 0.25°
apart, so each sensor snaps to the nearest beam (`env.actual_angles_deg` shows where they really point).
Distances are clipped at 1.5 m (GP2Y0A60SZ range). `cone_deg` lets a sensor average a few neighbouring rays.

**Conventions.** Angles: 0 = straight ahead, positive = left. Steering: positive = left. Action is
`np.array([[steering_rad, speed_mps]])`. The car is F1Tenth's 1/10-scale default for now.

**Known simplifications, all Phase 1 work:**
- All 8 sensors sit at the car's centre point, not spread along the front bumper.
- Output is distance, not the IR voltage curve. No fold-back below minimum range, latency, part-to-part spread.
- Noise is F1Tenth's built-in 1 cm Gaussian.
- One hand-made loop instead of random mazes. Corridor width (1.2 m) is a guess sized for the 1/10 car's
  turning radius (about 0.75 m); the real box maze width depends on the car we pick.
