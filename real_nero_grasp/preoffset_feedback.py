"""Bounded, display-only collision evidence for the virtual pose editor."""

from contextlib import contextmanager
import time

import numpy as np
from scipy.spatial import cKDTree


HIGHLIGHT_COLOR = [1., .05, .85]


class CollisionHighlights:
    def __init__(self, on_update=None):
        self.points = np.empty((0, 3), dtype=float)
        self.on_update = on_update
        self._last_update = -float("inf")

    def record(self, metrics):
        if not float(metrics.get("margin", 0.)) < 0.:
            return
        points = np.asarray(metrics.get("collision_points_base", []), dtype=float).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            return
        merged = np.vstack([self.points, points])
        # Bound only visualization traffic. These points never feed the planner.
        _, indices = np.unique(np.floor(merged / .002).astype(np.int64), axis=0, return_index=True)
        self.points = merged[np.sort(indices)]
        if len(self.points) > 4096:
            self.points = self.points[np.linspace(0, len(self.points) - 1, 4096, dtype=int)]
        now = time.monotonic()
        if self.on_update is not None and now - self._last_update >= .2:
            self._last_update = now
            self.on_update(self.points)


@contextmanager
def capture_collision_highlights(args, on_update=None):
    marker = object()
    previous = getattr(args, "_preoffset_collision_feedback", marker)
    feedback = CollisionHighlights(on_update)
    args._preoffset_collision_feedback = feedback
    try:
        yield feedback
    finally:
        if previous is marker:
            delattr(args, "_preoffset_collision_feedback")
        else:
            args._preoffset_collision_feedback = previous


def highlight_colors(points, original_colors, highlights):
    """Color observed blocking samples, retaining every other original RGB."""
    colors = np.asarray(original_colors, dtype=float).copy()
    highlights = np.asarray(highlights, dtype=float).reshape(-1, 3)
    if len(points) and len(highlights):
        distances, _ = cKDTree(highlights).query(np.asarray(points), k=1)
        colors[distances <= .003] = HIGHLIGHT_COLOR
    return colors
