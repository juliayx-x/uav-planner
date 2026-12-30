"""Request and response models. FastAPI validates requests against these
and uses them to generate the OpenAPI docs at /docs."""
from typing import Literal

from pydantic import BaseModel, Field, NonNegativeInt

# a voxel coordinate, sent as [x, y, z]
Coord = tuple[NonNegativeInt, NonNegativeInt, NonNegativeInt]

EnvType = Literal["random", "canyon", "clustered", "maze"]


class MapSummary(BaseModel):
    id: str
    source: Literal["saved", "generated"]
    shape: tuple[int, int, int]
    obstacle_count: int
    obstacle_fraction: float
    env: EnvType | None = None
    seed: int | None = None
    density: float | None = None


class MapCreate(BaseModel):
    env: EnvType
    seed: NonNegativeInt = 42
    # the generators need room for their obstacles: at least 12 x 12 x 6
    shape: tuple[
        int, int, int
    ] = Field((50, 50, 20), description="Map size in voxels (x, y, z), each at least (12, 12, 6)")
    density: float | None = Field(
        None, gt=0, le=0.6,
        description="Obstacle fraction, random maps only (default 0.15)",
    )


class MapObstacles(BaseModel):
    id: str
    shape: tuple[int, int, int]
    obstacles: list[Coord]
