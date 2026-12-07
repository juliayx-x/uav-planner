import numpy as np
from scipy.spatial import KDTree
import math


def dist_3d(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def supercover_3d(a, b):
    """Every voxel the straight segment between the centres of voxels a and b
    passes through. Where the segment crosses exactly through an edge or
    corner, all voxels touching that edge or corner are included, so the
    check is conservative (Bresenham skips some voxels the segment clips)."""
    cur = [int(v) for v in a]
    d = [int(b[i]) - cur[i] for i in range(3)]
    step = [1 if v > 0 else -1 for v in d]
    n = [abs(v) for v in d]
    k = [0, 0, 0]                     # boundaries crossed so far on each axis
    points = [tuple(cur)]

    while True:
        # the next boundary on axis i is crossed at t = (2k+1) / (2n)
        best, bn, bd = [], None, None
        for i in range(3):
            if k[i] >= n[i]:
                continue
            num, den = 2 * k[i] + 1, 2 * n[i]
            if bn is None or num * bd < bn * den:
                best, bn, bd = [i], num, den
            elif num * bd == bn * den:
                best.append(i)
        if not best:
            return points

        if len(best) > 1:             # crossing an edge/corner: add the voxels around it
            for mask in range(1, (1 << len(best)) - 1):
                c = list(cur)
                for j, i in enumerate(best):
                    if mask >> j & 1:
                        c[i] += step[i]
                points.append(tuple(c))

        for i in best:
            cur[i] += step[i]
            k[i] += 1
        points.append(tuple(cur))


def is_segment_free(grid, a, b):
    for (x, y, z) in supercover_3d(a, b):
        if not grid.is_free(x, y, z):
            return False
    return True


class RRTStarPlanner:
    def __init__(self, grid, start, goal, rng=None,
                 goal_bias=0.1, kd_rebuild_interval=50):
        self.grid = grid
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.goal_bias = goal_bias
        self.kd_rebuild_interval = kd_rebuild_interval

        self.nodes = [{"pos": self.start, "parent": None, "cost": 0.0}]
        self._children = [set()]

        self._kd_tree = None
        self._kd_tree_size = 0

    def _sample(self):
        if self.rng.random() < self.goal_bias:
            return self.goal

        sx, sy, sz = self.grid.shape
        while True:
            x = int(self.rng.integers(0, sx))
            y = int(self.rng.integers(0, sy))
            z = int(self.rng.integers(0, sz))
            if self.grid.is_free(x, y, z):
                return (x, y, z)

    def _build_kd_tree(self):
        positions = [n["pos"] for n in self.nodes]
        self._kd_tree = KDTree(positions)
        self._kd_tree_size = len(self.nodes)

    def _ensure_kd_tree(self, force=False):
        stale_count = len(self.nodes) - self._kd_tree_size
        if force or self._kd_tree is None or stale_count >= self.kd_rebuild_interval:
            self._build_kd_tree()

    def _nearest(self, sample_pos):
        # the tree is only rebuilt every kd_rebuild_interval nodes, so the
        # nodes added since then are checked by hand
        self._ensure_kd_tree()
        dist, idx = self._kd_tree.query(sample_pos)
        idx = int(idx)
        for i in range(self._kd_tree_size, len(self.nodes)):
            d = dist_3d(self.nodes[i]["pos"], sample_pos)
            if d < dist:
                dist, idx = d, i
        return idx, dist

    def _near(self, sample_pos, radius):
        self._ensure_kd_tree()
        idxs = list(self._kd_tree.query_ball_point(sample_pos, r=radius))
        for i in range(self._kd_tree_size, len(self.nodes)):
            if dist_3d(self.nodes[i]["pos"], sample_pos) <= radius:
                idxs.append(i)
        return idxs

    def _steer(self, from_pos, to_pos, step=3):
        from_pos = np.array(from_pos, dtype=float)
        to_pos = np.array(to_pos, dtype=float)

        direction = to_pos - from_pos
        dist = np.linalg.norm(direction)

        if dist <= step:
            new_pos = to_pos
        else:
            new_pos = from_pos + (direction / dist) * step

        return tuple(int(round(c)) for c in new_pos)

    def _extend(self, nearest_idx, sample_pos, step=3):
        nearest_pos = self.nodes[nearest_idx]["pos"]
        new_pos = self._steer(nearest_pos, sample_pos, step=step)

        if new_pos == nearest_pos:
            return None  # steering produced no movement — degenerate case

        if not self.grid.is_free(*new_pos):
            return None

        if not is_segment_free(self.grid, nearest_pos, new_pos):
            return None

        return new_pos

    def _choose_parent(self, new_pos, near_idxs, nearest_idx):
        best_idx = nearest_idx
        best_cost = self.nodes[nearest_idx]["cost"] + dist_3d(self.nodes[nearest_idx]["pos"], new_pos)

        for idx in near_idxs:
            candidate = self.nodes[idx]
            if not is_segment_free(self.grid, candidate["pos"], new_pos):
                continue  # can't actually connect through this node
            candidate_cost = candidate["cost"] + dist_3d(candidate["pos"], new_pos)
            if candidate_cost < best_cost:
                best_cost = candidate_cost
                best_idx = idx

        return best_idx, best_cost

    def _add_node(self, pos, parent_idx, cost):
        self.nodes.append({"pos": pos, "parent": parent_idx, "cost": cost})
        self._children.append(set())
        idx = len(self.nodes) - 1
        if parent_idx is not None:
            self._children[parent_idx].add(idx)
        return idx

    def _propagate_cost(self, idx):
        # after a node's cost drops, every node below it gets cheaper by the same path
        stack = [idx]
        while stack:
            i = stack.pop()
            for c in self._children[i]:
                self.nodes[c]["cost"] = self.nodes[i]["cost"] + dist_3d(self.nodes[i]["pos"], self.nodes[c]["pos"])
                stack.append(c)

    def _rewire(self, new_idx, near_idxs):
        new_node = self.nodes[new_idx]

        for near_idx in near_idxs:
            if near_idx == new_idx:
                continue

            near = self.nodes[near_idx]
            if not is_segment_free(self.grid, new_node["pos"], near["pos"]):
                continue

            new_cost = new_node["cost"] + dist_3d(new_node["pos"], near["pos"])
            if new_cost < near["cost"]:
                self._children[near["parent"]].discard(near_idx)
                self._children[new_idx].add(near_idx)
                near["parent"] = new_idx
                near["cost"] = new_cost
                self._propagate_cost(near_idx)

    def _step(self, step_size=3, rewire_radius=5):
        sample = self._sample()
        nearest_idx, _ = self._nearest(sample)

        new_pos = self._extend(nearest_idx, sample, step=step_size)
        if new_pos is None:
            return None  # extension failed (blocked or degenerate) — caller tries again

        near_idxs = self._near(new_pos, radius=rewire_radius)

        parent_idx, cost = self._choose_parent(new_pos, near_idxs, nearest_idx)
        new_idx = self._add_node(new_pos, parent_idx, cost)

        self._rewire(new_idx, near_idxs)

        return new_idx

    def search(self, max_iters=2000, step_size=3, rewire_radius=10, goal_threshold=3.0):
        for _ in range(max_iters):
            self._step(step_size=step_size, rewire_radius=rewire_radius)

        return self._extract_path(goal_threshold=goal_threshold)

    def _extract_path(self, goal_threshold=3.0):
        # cheapest way to the goal through a node that can see it, and the
        # path finishes on the goal itself rather than just near it
        best_idx = None
        best_cost = math.inf

        for idx, node in enumerate(self.nodes):
            d = dist_3d(node["pos"], self.goal)
            if d > goal_threshold:
                continue
            if not is_segment_free(self.grid, node["pos"], self.goal):
                continue
            if node["cost"] + d < best_cost:
                best_cost = node["cost"] + d
                best_idx = idx

        if best_idx is None:
            return None

        path = self._walk_to_root(best_idx)
        if path[-1] != self.goal:
            path.append(self.goal)
        return path

    def _walk_to_root(self, idx):
        path = []
        while idx is not None:
            node = self.nodes[idx]
            path.append(node["pos"])
            idx = node["parent"]
        path.reverse()
        return path