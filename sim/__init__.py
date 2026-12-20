"""Simulation code for the analog car.

Phase 0 uses F1Tenth Gym (pinned in pyproject.toml). `make_env` builds a one-car
environment whose observation is just the 8 distances our IR sensors would see.
"""
from .sensors import SENSOR_ANGLES_DEG, IRSensorObservation
from .tracks import corridor_track, test_loop
from .env import make_env

__all__ = ["SENSOR_ANGLES_DEG", "IRSensorObservation", "corridor_track", "test_loop", "make_env"]
