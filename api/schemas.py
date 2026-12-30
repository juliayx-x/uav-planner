"""Request and response models. FastAPI validates requests against these
and uses them to generate the OpenAPI docs at /docs."""
from typing import Literal

from pydantic import BaseModel, Field, NonNegativeInt, field_validator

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

    @field_validator("shape")
    @classmethod
    def shape_big_enough(cls, shape):
        if shape[0] < 12 or shape[1] < 12 or shape[2] < 6:
            raise ValueError("shape must be at least (12, 12, 6)")
        return shape


class MapObstacles(BaseModel):
    id: str
    shape: tuple[int, int, int]
    obstacles: list[Coord]


class RRTStarParams(BaseModel):
    """RRT* tuning. Defaults match RRTStarPlanner's own defaults."""
    max_iters: int = Field(2000, ge=1, description="Sampling iterations (capped by the server)")
    step_size: float = Field(3, gt=0)
    rewire_radius: float = Field(10, gt=0)
    goal_threshold: float = Field(3.0, gt=0)
    goal_bias: float = Field(0.1, ge=0, le=1)
    seed: NonNegativeInt = Field(0, description="Random seed: the same seed gives the same path")


class PlanRequest(BaseModel):
    map_id: str
    start: Coord
    goal: Coord
    algorithm: Literal["astar", "rrt_star"] = "astar"
    rrt_star: RRTStarParams = Field(default_factory=RRTStarParams,
                                    description="Only used when algorithm is rrt_star")


class PlanMetrics(BaseModel):
    time_ms: float
    nodes_explored: int
    waypoints: int | None = None
    path_length: float | None = None
    smoothness: int | None = Field(None, description="Heading changes over 45 degrees")
    altitude_utilisation: float | None = None


class PlanResponse(BaseModel):
    map_id: str
    algorithm: Literal["astar", "rrt_star"]
    success: bool
    path: list[Coord] | None = None
    metrics: PlanMetrics
