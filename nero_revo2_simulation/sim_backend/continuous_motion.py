"""Continuous, limit-checked joint curves for one MuJoCo motion stage."""
import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator


class ContinuousJointCurve:
    def __init__(self, nodes, lower, upper, duration, velocity=.35, acceleration=.7):
        nodes = np.asarray(nodes, dtype=float)
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if (nodes.ndim != 2 or nodes.shape[1] != 7 or len(nodes) < 2
                or not np.isfinite(nodes).all() or lower.shape != (7,) or upper.shape != (7,)
                or not np.isfinite(np.r_[lower, upper]).all() or np.any(lower > upper)):
            raise ValueError('连续阶段需要有限七轴路点和有效关节限位')
        if (not np.isfinite([duration, velocity, acceleration]).all()
                or min(duration, velocity, acceleration) <= 0):
            raise ValueError('阶段时长、速度和加速度限制必须为正数')
        if np.any(nodes < lower-1e-6) or np.any(nodes > upper+1e-6):
            raise ValueError('连续阶段路点超过关节限位')
        nodes = np.clip(nodes, lower, upper)
        # Repeated IK nodes must not introduce a zero-length stop segment.
        nodes = nodes[np.r_[True, np.linalg.norm(np.diff(nodes, axis=0), axis=1) > 1e-10]]
        if len(nodes) == 1:
            nodes = np.repeat(nodes, 2, axis=0)
            self.knots = np.array([0., 1.])
        else:
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))]
            self.knots = arc/arc[-1]
        # One shared spline crosses intermediate nodes without restarting a
        # rest-to-rest trajectory. Shape-preserving slopes avoid limit overshoot.
        slopes = PchipInterpolator(self.knots, nodes).derivative()(self.knots)
        slopes[[0, -1]] = 0.
        self.spline = CubicHermiteSpline(self.knots, nodes, slopes)
        extrema = list(self.knots)
        for order in (1, 2):
            for axis in self.spline.derivative(order).roots(extrapolate=False):
                extrema.extend(float(x) for x in axis if np.isfinite(x) and 0 <= x <= 1)
        extrema = np.unique(extrema)
        values = self.spline(extrema)
        if np.any(values < lower-1e-6) or np.any(values > upper+1e-6):
            raise ValueError('连续阶段插值超过关节限位')
        peak_speed = float(np.max(np.abs(self.spline(extrema, 1))))
        sides = np.unique(np.r_[self.knots, np.maximum(0., np.nextafter(self.knots, -np.inf))])
        peak_acceleration = float(np.max(np.abs(self.spline(sides, 2))))
        self.duration = max(float(duration), peak_speed/velocity,
                            np.sqrt(peak_acceleration/acceleration))

    def position(self, time):
        return self.spline(np.clip(np.asarray(time)/self.duration, 0., 1.))
