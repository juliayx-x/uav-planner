"""Run a planner for an API request. Kept apart from the routes so the
planning logic can be tested and reused without HTTP."""
import time

import numpy as np

from api.schemas import PlanMetrics, PlanRequest, PlanResponse
from uav_planner.metrics import altitude_utilisation, path_length, path_smoothness
from uav_planner.planners.astar import AStarPlanner
from uav_planner.planners.rrt_star import RRTStarPlanner


class InvalidPlanRequest(ValueError):
    pass


def check_request(grid, req: PlanRequest, max_rrt_iters: int):
    """Reject requests the planners can't answer sensibly, with a clear reason."""
    for name, point in (("start", req.start), ("goal", req.goal)):
        if not grid.in_bounds(*point):
            raise InvalidPlanRequest(f"{name} {list(point)} is outside the map {list(grid.shape)}")
        if not grid.is_free(*point):
            raise InvalidPlanRequest(f"{name} {list(point)} is inside an obstacle")
    if req.algorithm == "rrt_star" and req.rrt_star.max_iters > max_rrt_iters:
        raise InvalidPlanRequest(f"rrt_star.max_iters must be at most {max_rrt_iters}")


def run_plan(grid, req: PlanRequest, max_rrt_iters: int) -> PlanResponse:
    check_request(grid, req, max_rrt_iters)

    t0 = time.perf_counter()
    if req.algorithm == "astar":
        planner = AStarPlanner(grid, req.start, req.goal)
        path = planner.search()
        nodes_explored = planner.metrics["nodes_expanded"]
    else:
        p = req.rrt_star
        planner = RRTStarPlanner(grid, req.start, req.goal,
                                 rng=np.random.default_rng(p.seed), goal_bias=p.goal_bias)
        path = planner.search(max_iters=p.max_iters, step_size=p.step_size,
                              rewire_radius=p.rewire_radius, goal_threshold=p.goal_threshold)
        nodes_explored = len(planner.nodes)
    time_ms = (time.perf_counter() - t0) * 1000

    metrics = PlanMetrics(time_ms=round(time_ms, 3), nodes_explored=nodes_explored)
    if path is not None:
        path = [tuple(int(c) for c in p) for p in path]
        metrics.waypoints = len(path)
        metrics.path_length = round(path_length(path), 4)
        metrics.smoothness = path_smoothness(path)
        metrics.altitude_utilisation = round(altitude_utilisation(path, grid), 4)

    return PlanResponse(map_id=req.map_id, algorithm=req.algorithm,
                        success=path is not None, path=path, metrics=metrics)
