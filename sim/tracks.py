"""Build F1Tenth tracks (occupancy maps) from a list of corridor waypoints.

F1Tenth normally downloads race tracks by name. We want maze-like corridors instead, so this
file draws our own map: every pixel within `width/2` of the centerline polyline is free
space (255), everything else is wall (0). The centerline is kept so F1Tenth can place the
car at reset (and later so the pure-pursuit expert can follow it).

This is deliberately simple. The proper random maze generator (box-sized walls, held-out test
layouts) is Phase 1.
"""
from __future__ import annotations

import numpy as np
from f1tenth_gym.envs.track import Raceline, Track
from f1tenth_gym.envs.track.track import TrackSpec


def _densify(points: np.ndarray, step: float) -> np.ndarray:
    """Insert points every `step` metres along a closed polyline (last point != first)."""
    out = []
    closed = np.vstack([points, points[:1]])
    for a, b in zip(closed[:-1], closed[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        t = np.arange(n)[:, None] / n
        out.append(a + t * (b - a))
    return np.vstack(out)


def _distance_to_polyline(px: np.ndarray, py: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Distance from every pixel centre to the closest segment of a closed polyline."""
    closed = np.vstack([points, points[:1]])
    best = np.full(px.shape, np.inf)
    for a, b in zip(closed[:-1], closed[1:]):
        d = b - a
        t = ((px - a[0]) * d[0] + (py - a[1]) * d[1]) / max(d @ d, 1e-12)
        t = np.clip(t, 0.0, 1.0)
        best = np.minimum(best, np.hypot(px - (a[0] + t * d[0]), py - (a[1] + t * d[1])))
    return best


def corridor_track(waypoints, width: float = 1.2, resolution: float = 0.05, margin: float = 1.0, speed: float = 1.0) -> Track:
    """Closed-loop corridor through `waypoints` (metres), `width` metres wide.

    Returns an F1Tenth `Track` that can be passed straight in as config["map"].
    """
    pts = np.asarray(waypoints, dtype=float)
    lo = pts.min(axis=0) - width / 2 - margin
    hi = pts.max(axis=0) + width / 2 + margin
    n_cols = int(np.ceil((hi[0] - lo[0]) / resolution))
    n_rows = int(np.ceil((hi[1] - lo[1]) / resolution))

    # Row 0 of F1Tenth's occupancy map is the BOTTOM of the map (they flip the image on load),
    # so row index grows with y and column index grows with x.
    xs = lo[0] + (np.arange(n_cols) + 0.5) * resolution
    ys = lo[1] + (np.arange(n_rows) + 0.5) * resolution
    px, py = np.meshgrid(xs, ys)
    free = _distance_to_polyline(px, py, pts) <= width / 2
    occupancy = np.where(free, 255.0, 0.0).astype(np.float32)

    spec = TrackSpec(
        name="corridor", image=None, resolution=resolution, origin=(float(lo[0]), float(lo[1]), 0.0),
        negate=0, occupied_thresh=0.65, free_thresh=0.196,
    )
    center = _densify(pts, step=0.1)
    centerline = Raceline(
        xs=center[:, 0].astype(np.float32),
        ys=center[:, 1].astype(np.float32),
        velxs=np.full(len(center), speed, dtype=np.float32),
    )
    return Track(spec=spec, occupancy_map=occupancy, centerline=centerline, raceline=centerline)


# A small hand-made loop with left AND right 90-degree turns, for smoke tests and for tuning
# the Phase 0 baseline. Units are metres. Counter-clockwise; the car starts at the first point,
# in the middle of the bottom straight, facing +x.
TEST_LOOP_WAYPOINTS = [(3, 0), (6, 0), (6, 3), (3, 3), (3, 6), (6, 6), (6, 9), (0, 9), (0, 0)]


def test_loop(width: float = 1.2) -> Track:
    return corridor_track(TEST_LOOP_WAYPOINTS, width=width)
