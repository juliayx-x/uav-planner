import numpy as np
from uav_planner.planners.rrt_star import RRTStarPlanner, dist_3d


class SimpleGrid:
    def __init__(self, size=10, obstacles=None):
        self.size = size
        self.shape = (size, size, size)
        self.obstacles = obstacles or set()

    def is_free(self, x, y, z):
        if not (0 <= x < self.size and 0 <= y < self.size and 0 <= z < self.size):
            return False
        return (x, y, z) not in self.obstacles


def test_finds_path_in_empty_grid():
    grid = SimpleGrid(size=20)
    rng = np.random.default_rng(seed=1)
    planner = RRTStarPlanner(grid, (0, 0, 0), (15, 15, 15), rng=rng)
    path = planner.search(max_iters=1000)

    assert path is not None
    assert len(path) > 0


def test_returns_none_when_blocked():
    size = 10
    obstacles = set()
    gx, gy, gz = 8, 8, 8
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                nx, ny, nz = gx+dx, gy+dy, gz+dz
                if 0 <= nx < size and 0 <= ny < size and 0 <= nz < size:
                    obstacles.add((nx, ny, nz))

    grid = SimpleGrid(size=size, obstacles=obstacles)
    rng = np.random.default_rng(seed=1)
    planner = RRTStarPlanner(grid, (0, 0, 0), (gx, gy, gz), rng=rng)
    path = planner.search(max_iters=1000, goal_threshold=1.0)

    assert path is None


def test_path_starts_at_start():
    grid = SimpleGrid(size=20)
    rng = np.random.default_rng(seed=2)
    start, goal = (1, 1, 1), (15, 15, 15)
    planner = RRTStarPlanner(grid, start, goal, rng=rng)
    path = planner.search(max_iters=1000)

    assert path is not None
    assert path[0] == start
    assert path[-1] == goal


def test_path_avoids_obstacles():
    size = 20
    obstacles = {(x, 10, 10) for x in range(size)}
    grid = SimpleGrid(size=size, obstacles=obstacles)
    rng = np.random.default_rng(seed=3)
    planner = RRTStarPlanner(grid, (0, 0, 0), (19, 19, 19), rng=rng)
    path = planner.search(max_iters=1000)

    assert path is not None
    for voxel in path:
        assert voxel not in obstacles


def test_deterministic_with_same_seed():
    grid = SimpleGrid(size=20)

    rng1 = np.random.default_rng(seed=42)
    planner1 = RRTStarPlanner(grid, (0, 0, 0), (15, 15, 15), rng=rng1)
    path1 = planner1.search(max_iters=1000)

    rng2 = np.random.default_rng(seed=42)
    planner2 = RRTStarPlanner(grid, (0, 0, 0), (15, 15, 15), rng=rng2)
    path2 = planner2.search(max_iters=1000)

    assert path1 == path2

def test_segment_check_catches_clipped_corner():
    from uav_planner.planners.rrt_star import is_segment_free
    # the segment (0,0,0)->(3,1,0) passes exactly through the corner shared by
    # (1,0,0), (2,0,0), (1,1,0) and (2,1,0); Bresenham never visits (2,0,0)
    grid = SimpleGrid(size=5, obstacles={(2, 0, 0)})
    assert not is_segment_free(grid, (0, 0, 0), (3, 1, 0))


def test_segment_check_diagonal_gap():
    from uav_planner.planners.rrt_star import is_segment_free
    # a pure diagonal between two blocked cells squeezes through their shared edge
    grid = SimpleGrid(size=5, obstacles={(1, 0, 0), (0, 1, 0)})
    assert not is_segment_free(grid, (0, 0, 0), (1, 1, 0))


def test_nearest_includes_nodes_added_since_kd_rebuild():
    grid = SimpleGrid(size=20)
    planner = RRTStarPlanner(grid, (0, 0, 0), (15, 15, 15),
                             rng=np.random.default_rng(0), kd_rebuild_interval=50)
    planner._nearest((0, 0, 0))                     # build the tree with just the root
    new_idx = planner._add_node((10, 10, 10), 0, dist_3d((0, 0, 0), (10, 10, 10)))

    idx, dist = planner._nearest((11, 10, 10))
    assert idx == new_idx
    assert dist == 1.0
    assert new_idx in planner._near((11, 10, 10), radius=2)


def test_costs_stay_consistent_after_rewiring():
    grid = SimpleGrid(size=20, obstacles={(x, 10, z) for x in range(16) for z in range(20)})
    planner = RRTStarPlanner(grid, (0, 0, 0), (5, 19, 5), rng=np.random.default_rng(4))
    planner.search(max_iters=1500)

    for node in planner.nodes:
        if node["parent"] is None:
            continue
        parent = planner.nodes[node["parent"]]
        expected = parent["cost"] + dist_3d(parent["pos"], node["pos"])
        assert abs(node["cost"] - expected) < 1e-9


def test_path_ends_on_goal_without_goal_bias():
    grid = SimpleGrid(size=20)
    goal = (15, 15, 15)
    planner = RRTStarPlanner(grid, (0, 0, 0), goal, rng=np.random.default_rng(5), goal_bias=0.0)
    path = planner.search(max_iters=1000)

    assert path is not None
    assert path[-1] == goal
