"""One place that builds the environment we actually use."""
from __future__ import annotations

import gymnasium as gym

from .sensors import DEFAULT_MAX_RANGE_M, SENSOR_ANGLES_DEG, IRSensorObservation


def make_env(track, angles_deg=SENSOR_ANGLES_DEG, max_range_m=DEFAULT_MAX_RANGE_M, cone_deg=0.0,
             config: dict | None = None, render_mode=None):
    """F1Tenth Gym with one car on `track`, observing 8 IR-style distances.

    Action: np.array([[steering_angle_rad, speed_m_per_s]]) (F1Tenth's default control input;
    positive steering = left). Car parameters are F1Tenth's 1/10-scale defaults for now; Phase 1
    rescales them to the car we pick.

    The full F1Tenth observation is still reachable through `env.unwrapped` (e.g. the car
    pose for plotting): `env.unwrapped.sim.agents[0].state` = [x, y, steer, v, yaw, ...].
    """
    base_config = {
        "map": track,
        "num_agents": 1,
        "observation_config": {"type": "original"},
        "reset_config": {"type": "cl_grid_static"},
    }
    if config:
        base_config.update(config)
    env = gym.make("f1tenth_gym:f1tenth-v0", config=base_config, render_mode=render_mode)
    return IRSensorObservation(env, angles_deg=angles_deg, max_range_m=max_range_m, cone_deg=cone_deg)
