import os
from dataclasses import dataclass
from pathlib import Path

from uav_planner.paths import MAPS_DIR


@dataclass(frozen=True)
class Settings:
    # folder of saved .npy maps that are served read-only
    maps_dir: Path = MAPS_DIR
    # generated maps are kept in memory; the oldest is dropped past this many
    max_generated_maps: int = 50
    # upper limits that stop one request from tying up the server
    max_rrt_iters: int = 20000
    max_map_dim: int = 100

    @classmethod
    def from_env(cls):
        """Read settings from UAV_* environment variables, falling back to defaults."""
        return cls(
            maps_dir=Path(os.environ.get("UAV_MAPS_DIR", MAPS_DIR)),
            max_generated_maps=int(os.environ.get("UAV_MAX_GENERATED_MAPS", cls.max_generated_maps)),
            max_rrt_iters=int(os.environ.get("UAV_MAX_RRT_ITERS", cls.max_rrt_iters)),
            max_map_dim=int(os.environ.get("UAV_MAX_MAP_DIM", cls.max_map_dim)),
        )
