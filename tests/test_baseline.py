import numpy as np

from sim.baseline import DT, unique_dir, weave_rms


def test_unique_dir_never_reuses_a_folder(tmp_path):
    a = unique_dir(tmp_path, "run")
    b = unique_dir(tmp_path, "run")
    c = unique_dir(tmp_path, "run")
    assert len({a, b, c}) == 3 and all(d.is_dir() for d in (a, b, c))


def test_weave_ignores_steady_turning_but_sees_zigzag():
    t = np.arange(0, 10, DT)
    steady_turn = 0.5 * t                          # constant 0.5 rad/s yaw rate, like a long corner
    zigzag = 0.2 * np.sin(2 * np.pi * 2 * t)       # heading wiggling at 2 Hz
    assert weave_rms(steady_turn) < 1e-6
    assert weave_rms(zigzag) > 1.0
