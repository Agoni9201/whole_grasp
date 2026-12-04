"""Physical table geometry in base_link, in metres."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TablePlane:
    """Unit upward normal and offset satisfying n dot p + d = 0."""
    normal: tuple
    d: float

    def __post_init__(self):
        coefficients = np.asarray([*self.normal, self.d], dtype=float)
        if coefficients.shape != (4,) or not np.isfinite(coefficients).all():
            raise ValueError("Table plane must be a finite 4-vector")
        length = np.linalg.norm(coefficients[:3])
        if length == 0 or coefficients[2] == 0:
            raise ValueError("Table plane must have a nonzero upward normal")
        coefficients /= np.copysign(length, coefficients[2])
        object.__setattr__(self, "normal", tuple(coefficients[:3]))
        object.__setattr__(self, "d", float(coefficients[3]))

    @classmethod
    def from_table_z(cls, z):
        return cls((0., 0., 1.), -float(z))

    @classmethod
    def from_plane(cls, coeffs):
        coefficients = np.asarray(coeffs, dtype=float)
        if coefficients.shape != (4,) or not np.isfinite(coefficients).all():
            raise ValueError("Table plane must be a finite 4-vector")
        return cls(tuple(coefficients[:3]), coefficients[3])

    @classmethod
    def from_args(cls, args):
        plane = getattr(args, "table_plane", None)
        if plane is not None:
            return cls.from_plane(plane)
        z = getattr(args, "grasp_table_reference_z", None)
        if z is None:
            z = getattr(args, "table_z", 0.)
        return cls.from_table_z(0. if z is None else z)

    def signed_height(self, points):
        return np.asarray(points) @ np.asarray(self.normal) + self.d

    def z_at(self, xy):
        return -(np.asarray(xy) @ np.asarray(self.normal[:2]) + self.d) / self.normal[2]

    def project(self, points):
        return np.asarray(points) - np.asarray(self.signed_height(points))[..., None] * self.normal

    def tilt_deg(self):
        return float(np.rad2deg(np.arccos(np.clip(self.normal[2], -1., 1.))))

    def is_horizontal(self, tol_deg=1e-6):
        return self.tilt_deg() <= tol_deg

    def to_list(self):
        return [*self.normal, self.d]

    def T_table_from_base(self):
        # Rotate about the closest plane point, then make that point the origin.
        normal = np.asarray(self.normal)
        axis = np.cross(normal, [0., 0., 1.])
        skew = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]],
                         [-axis[1], axis[0], 0.]])
        transform = np.eye(4)
        transform[:3, :3] += skew + skew @ skew / (1. + normal[2])
        transform[:3, 3] = transform[:3, :3] @ (self.d * normal)
        return transform

    def T_base_from_table(self):
        return np.linalg.inv(self.T_table_from_base())


def fit_plane_svd(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Need at least three finite XYZ contact points")
    center = points.mean(axis=0)
    _, singular, vectors = np.linalg.svd(points - center, full_matrices=False)
    if singular[1] <= np.finfo(float).eps * max(points.shape) * singular[0]:
        raise ValueError("Contact points must be non-collinear")
    plane = TablePlane(tuple(vectors[-1]), -vectors[-1] @ center)
    residuals = plane.signed_height(points)
    return plane, float(np.sqrt(np.mean(residuals ** 2))), residuals
