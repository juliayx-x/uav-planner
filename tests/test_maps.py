import numpy as np
from uav_planner.maps.random_map import RandomMapGenerator


def test_random_map_density_matches_request():
    shape = (50, 50, 20)
    density = 0.15
    vg = RandomMapGenerator(seed=0, density=density)._place_obstacles(np.random.default_rng(0), shape)
    assert vg.grid.sum() == int(np.prod(shape) * density)
