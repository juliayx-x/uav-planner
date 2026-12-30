"""In-memory map store: saved .npy maps plus maps generated on request."""
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from uav_planner.maps.canyon_map import CanyonMapGenerator
from uav_planner.maps.clustered_map import ClusteredMapGenerator
from uav_planner.maps.maze_map import MazeMapGenerator
from uav_planner.maps.random_map import RandomMapGenerator
from uav_planner.voxel_grid import VoxelGrid

log = logging.getLogger(__name__)

ENV_TYPES = ("random", "canyon", "clustered", "maze")


class MapNotFound(KeyError):
    pass


class MapGenerationError(ValueError):
    pass


@dataclass
class MapRecord:
    id: str
    source: str            # "saved" (from a .npy file) or "generated"
    grid: VoxelGrid
    env: str | None = None
    seed: int | None = None
    density: float | None = None

    @property
    def obstacle_count(self):
        return int(self.grid.grid.sum())

    @property
    def obstacle_fraction(self):
        return self.obstacle_count / self.grid.grid.size


def _to_voxel_grid(arr):
    vg = VoxelGrid(*arr.shape)
    vg.grid = (arr != 0).astype(np.uint8)
    return vg


def generated_map_id(env, shape, seed, density=None):
    """Same request -> same id, so generating a map twice is harmless."""
    sx, sy, sz = shape
    map_id = f"{env}_{sx}x{sy}x{sz}_seed{seed}"
    if env == "random":
        map_id += f"_d{round(density * 100)}"
    return map_id


class MapStore:
    def __init__(self, maps_dir, max_generated=50):
        self.max_generated = max_generated
        self._saved = {}
        self._generated = OrderedDict()   # oldest first, for eviction
        self._lock = threading.Lock()     # sync endpoints run in a thread pool
        self._load_saved(maps_dir)

    def _load_saved(self, maps_dir):
        if not maps_dir.is_dir():
            log.warning("maps folder %s does not exist; no saved maps loaded", maps_dir)
            return
        for path in sorted(maps_dir.glob("*.npy")):
            arr = np.load(path)
            if arr.ndim != 3:
                log.warning("skipping %s: expected a 3D array, got shape %s", path.name, arr.shape)
                continue
            self._saved[path.stem] = MapRecord(id=path.stem, source="saved", grid=_to_voxel_grid(arr))
        log.info("loaded %d saved maps from %s", len(self._saved), maps_dir)

    def list(self):
        with self._lock:
            return list(self._saved.values()) + list(self._generated.values())

    def get(self, map_id):
        with self._lock:
            if map_id in self._saved:
                return self._saved[map_id]
            if map_id in self._generated:
                self._generated.move_to_end(map_id)   # recently used: keep it longer
                return self._generated[map_id]
        raise MapNotFound(map_id)

    def generate(self, env, shape, seed, density=None):
        """Return (record, created). created is False if the map already existed."""
        if env not in ENV_TYPES:
            raise MapGenerationError(f"unknown map type '{env}'")
        if env == "random" and density is None:
            density = 0.15
        if env != "random":
            density = None   # only the random generator has a density

        map_id = generated_map_id(env, shape, seed, density)
        with self._lock:
            if map_id in self._generated:
                self._generated.move_to_end(map_id)
                return self._generated[map_id], False

        vg = self._build(env, shape, seed, density)   # slow part, outside the lock
        record = MapRecord(id=map_id, source="generated", grid=vg, env=env, seed=seed, density=density)

        with self._lock:
            self._generated[map_id] = record
            while len(self._generated) > self.max_generated:
                evicted, _ = self._generated.popitem(last=False)
                log.info("evicted generated map %s", evicted)
        return record, True

    @staticmethod
    def _build(env, shape, seed, density):
        try:
            if env == "random":
                return RandomMapGenerator(seed=seed, density=density).generate(shape=shape)
            if env == "canyon":
                return CanyonMapGenerator(seed=seed).generate(shape=shape)
            if env == "clustered":
                return ClusteredMapGenerator(seed=seed).generate(shape=shape)
            return MazeMapGenerator(seed=seed).generate(shape=shape)
        except ValueError as e:   # generators raise this when no connected map was found
            raise MapGenerationError(str(e)) from e
