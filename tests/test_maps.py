import numpy as np
from uav_planner.maps.random_map import RandomMapGenerator


def test_random_map_density_matches_request():
    shape = (50, 50, 20)
    density = 0.15
    vg = RandomMapGenerator(seed=0, density=density)._place_obstacles(np.random.default_rng(0), shape)
    assert vg.grid.sum() == int(np.prod(shape) * density)


def test_clustered_spheres_are_symmetric():
    from uav_planner.maps.clustered_map import ClusteredMapGenerator
    vg = ClusteredMapGenerator(seed=0)._place_clusters(np.random.default_rng(1), (50, 50, 20), 1)
    occ = np.argwhere(vg.grid == 1)
    # a ball of radius r spans 2r+1 cells in x and y (z can be cut off by the map)
    width = occ.max(axis=0) - occ.min(axis=0) + 1
    assert width[0] % 2 == 1
    assert width[1] % 2 == 1
