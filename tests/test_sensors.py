import numpy as np
import pytest

import sim
from sim.sensors import beam_indices


def test_beam_indices_default_lidar():
    # F1Tenth default: 1080 beams over 4.7 rad. 0 deg is the middle, -90 is right, +90 is left.
    idx = beam_indices([-90, 0, 90], num_beams=1080, fov_rad=4.7)
    assert idx[1] in (539, 540)
    assert idx[0] < idx[1] < idx[2]
    assert idx[0] + idx[2] == 1079  # symmetric about the centre


def test_angle_outside_fov_rejected():
    with pytest.raises(ValueError):
        beam_indices([150], num_beams=1080, fov_rad=4.7)


@pytest.fixture(scope="module")
def env():
    return sim.make_env(sim.test_loop(width=1.2))


def test_readings_at_start(env):
    # Car starts in the middle of a 1.2 m wide straight, facing along it.
    # Tolerance: the map has 5 cm pixels and F1Tenth adds 1 cm lidar noise.
    obs, _ = env.reset()
    assert obs.shape == (8,)
    assert obs[0] == pytest.approx(0.6, abs=0.08)   # right wall, 90 deg
    assert obs[7] == pytest.approx(0.6, abs=0.08)   # left wall, 90 deg
    assert obs[3] == pytest.approx(1.5) and obs[4] == pytest.approx(1.5)  # nothing ahead within range


def test_left_right_not_swapped(env):
    # Steer hard left for a moment: the car's nose swings toward the LEFT wall, so the
    # front-left sensors must now read shorter than the front-right ones.
    env.reset()
    for _ in range(40):
        obs, *_ = env.step(np.array([[0.4, 1.0]]))
    assert obs[5] < obs[2]
