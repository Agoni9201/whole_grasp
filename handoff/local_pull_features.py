"""Causal short-history torque features for offline action pilots only.

No fixed held-object baseline, force interpretation or control permission.
The two consecutive one-second segments use only timestamps up to the endpoint.
"""
from __future__ import annotations

import numpy as np

FEATURE_VERSION = 'local_two_second_median_peak_mad_slope_change_v1'
FEATURE_NAMES = [f'{kind}_J{i}' for kind in
    ('median_difference', 'peak_from_previous_median', 'recent_mad', 'slope_difference')
    for i in range(1, 8)]


def local_features(times, torques):
    t, x = np.asarray(times, float), np.asarray(torques, float)
    if (t.ndim != 1 or len(t) < 20 or x.shape != (len(t), 7)
            or not np.isfinite(t).all() or not np.isfinite(x).all()
            or np.any(np.diff(t) <= 0) or t[-1]-t[0] < 1.8
            or t[-1]-t[0] > 2.+1e-7 or np.max(np.diff(t)) > .1+1e-9):
        raise ValueError('local features require a coherent causal two-second seven-axis window')
    early_mask = t <= t[-1]-1.
    late_mask = ~early_mask
    if min(int(early_mask.sum()), int(late_mask.sum())) < 10:
        raise ValueError('each one-second segment needs at least ten samples')
    early, late = x[early_mask], x[late_mask]
    early_median, late_median = np.median(early, axis=0), np.median(late, axis=0)

    def slope(mask):
        centered = t[mask]-t[mask].mean()
        return centered @ x[mask] / (centered @ centered)

    return np.r_[late_median-early_median,
        np.max(np.abs(late-early_median), axis=0),
        np.median(np.abs(late-late_median), axis=0),
        slope(late_mask)-slope(early_mask)]
