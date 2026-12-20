"""Turn F1Tenth Gym's 1080-beam lidar into the 8 IR distance sensors the real car will have.

How F1Tenth's lidar is laid out
-------------------------------
The simulated lidar sits at the car's reference point and returns `num_beams` ranges
(1080 by default) spread evenly over `fov` radians (4.7 rad, about 269 deg by default).
Beam 0 points at -fov/2 (to the car's RIGHT) and the last beam points at +fov/2 (to the
LEFT). Angles follow the usual math convention: 0 = straight ahead, positive = counter-
clockwise = left. With the defaults the beams are about 0.25 deg apart.

What this file does
-------------------
For each of our 8 sensor angles it picks the lidar beam (or a small cone of beams) closest
to that angle, and clips the distance to the sensor's maximum range. That's all: no IR
voltage curve, noise model or latency yet. Those are Phase 1 work and slot in at
`IRSensorObservation.observation()` below.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

# Sensor fan from PLAN.md section 2.2: +-90, +-55, +-25, +-8 degrees.
# Ordered right to left so index 0 is the rightmost sensor (same order as the lidar).
# These are a starting point; Phase 1 tunes them in the sim.
SENSOR_ANGLES_DEG = np.array([-90.0, -55.0, -25.0, -8.0, 8.0, 25.0, 55.0, 90.0])

# Planning sensor: Sharp GP2Y0A60SZ, rated 10-150 cm. The side sensors may become the shorter
# GP2Y0A41 (4-30 cm) later; pass a per-sensor array to `max_range_m` when that is decided.
DEFAULT_MAX_RANGE_M = 1.5


def beam_indices(angles_deg: np.ndarray, num_beams: int, fov_rad: float) -> np.ndarray:
    """Index of the lidar beam closest to each requested angle.

    Beam i points at  -fov/2 + i * fov/(num_beams - 1)  radians, so we invert that.
    """
    angles = np.deg2rad(np.asarray(angles_deg, dtype=float))
    if np.any(np.abs(angles) > fov_rad / 2):
        raise ValueError(f"sensor angles {angles_deg} fall outside the lidar field of view (+-{np.rad2deg(fov_rad / 2):.1f} deg)")
    increment = fov_rad / (num_beams - 1)
    return np.rint((angles + fov_rad / 2) / increment).astype(int)


class IRSensorObservation(gym.ObservationWrapper):
    """Replace the F1Tenth observation with 8 distances (metres), one per IR sensor.

    Parameters
    ----------
    env : an F1Tenth env with observation_config {"type": "original"} and one agent.
    angles_deg : sensor directions, degrees, 0 = straight ahead, positive = left.
    max_range_m : distance reported when nothing is closer (scalar or one value per sensor).
    cone_deg : full width of each sensor's cone. 0 means one lidar ray per sensor. With a
        cone, the sensor reports the MEAN of the rays inside it (a first rough stand-in for
        how an IR spot averages over a patch of wall; Phase 1 replaces this with a proper model).
    """

    def __init__(self, env, angles_deg=SENSOR_ANGLES_DEG, max_range_m=DEFAULT_MAX_RANGE_M, cone_deg=0.0):
        super().__init__(env)
        sim = env.unwrapped.sim
        scanner = sim.agents[0].scan_simulator
        self.num_beams = scanner.num_beams
        self.fov = scanner.fov
        self.angles_deg = np.asarray(angles_deg, dtype=float)
        self.max_range_m = np.broadcast_to(np.asarray(max_range_m, dtype=float), self.angles_deg.shape).copy()

        increment_deg = np.rad2deg(self.fov / (self.num_beams - 1))
        half_width = int(round((cone_deg / 2) / increment_deg))
        centers = beam_indices(self.angles_deg, self.num_beams, self.fov)
        # (n_sensors, rays_per_sensor) table of lidar indices to read
        self.ray_table = centers[:, None] + np.arange(-half_width, half_width + 1)[None, :]
        self.ray_table = np.clip(self.ray_table, 0, self.num_beams - 1)
        # The angle each sensor ACTUALLY points at after snapping to the nearest beam
        self.actual_angles_deg = -np.rad2deg(self.fov) / 2 + centers * increment_deg

        self.observation_space = gym.spaces.Box(
            low=0.0, high=float(self.max_range_m.max()), shape=self.angles_deg.shape, dtype=np.float32
        )

    def observation(self, obs):
        scan = np.asarray(obs["scans"][0])          # full lidar scan of agent 0
        rays = scan[self.ray_table]                  # (n_sensors, rays_per_sensor)
        dist = rays.mean(axis=1)
        dist = np.clip(dist, 0.0, self.max_range_m)
        return dist.astype(np.float32)
