"""Path quality metrics shared by the benchmark and the API."""
import math

import numpy as np


def path_length(path):
    """Euclidean length of a path of voxel coordinates."""
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def path_smoothness(path):
    """Number of heading changes sharper than 45 degrees (lower is smoother)."""
    if len(path) < 3:
        return 0

    changes = 0
    for i in range(1, len(path) - 1):
        v1 = np.array(path[i])   - np.array(path[i-1])
        v2 = np.array(path[i+1]) - np.array(path[i])
        cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        if np.arccos(np.clip(cos_a, -1, 1)) > np.pi/4:
            changes += 1
    return changes


def altitude_utilisation(path, grid):
    """Fraction of waypoints in the upper half of the map."""
    z_threshold = grid.shape[2] // 2
    if not path:
        return 0.0
    above = sum(1 for p in path if p[2] >= z_threshold)
    return above / len(path)
