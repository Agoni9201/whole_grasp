"""Binary occupancy entropy in bits and the NBV gain mask."""

import numpy as np
from scipy.special import xlog1py, xlogy


def binary_entropy(p):
    """Evaluate Bernoulli entropy, including exactly zero at p=0 and p=1."""
    p = np.asarray(p)
    p = p.astype(np.result_type(p.dtype, np.float32), copy=False)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("occupancy probabilities must be in [0, 1]")
    return -(xlogy(p, p) + xlog1py(1 - p, -p)) / np.log(2)


def effective_entropy(voxel_map, *, zero_gain_for_known_free=True):
    """Suppress gain for voxels currently classified as free, when requested."""
    entropy = binary_entropy(voxel_map.probabilities())
    if zero_gain_for_known_free:
        entropy[voxel_map.free_mask()] = 0.0
    return entropy
