import math

import pytest


def assert_valid_path(path, start, goal):
    assert path[0] == list(start)
    assert path[-1] == list(goal)


@pytest.mark.parametrize("algorithm", ["astar", "rrt_star"])
def test_plan_on_empty_map(client, algorithm):
    req = {"map_id": "empty", "start": [0, 0, 0], "goal": [9, 9, 4], "algorithm": algorithm}
    r = client.post("/plan", json=req)
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert body["algorithm"] == algorithm
    assert_valid_path(body["path"], req["start"], req["goal"])

    m = body["metrics"]
    assert m["waypoints"] == len(body["path"])
    assert m["path_length"] >= math.dist((0, 0, 0), (9, 9, 4)) - 1e-6
    assert m["time_ms"] > 0 and m["nodes_explored"] > 0


def test_astar_goes_through_the_gap(client):
    req = {"map_id": "wall", "start": [0, 0, 0], "goal": [9, 9, 4]}
    body = client.post("/plan", json=req).json()
    assert body["success"] is True
    gap_cells = [p for p in body["path"] if p[0] == 5]
    assert gap_cells and all(p[1] in (4, 5) and p[2] in (0, 1) for p in gap_cells)


@pytest.mark.parametrize("algorithm", ["astar", "rrt_star"])
def test_no_path_is_200_with_success_false(client, algorithm):
    # a valid request whose goal just can't be reached
    r = client.post("/plan", json={"map_id": "sealed", "start": [0, 0, 0], "goal": [9, 9, 4],
                                   "algorithm": algorithm, "rrt_star": {"max_iters": 300}})
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is False
    assert body["path"] is None
    assert body["metrics"]["path_length"] is None


def test_rrt_star_same_seed_same_path(client):
    req = {"map_id": "empty", "start": [0, 0, 0], "goal": [9, 9, 4],
           "algorithm": "rrt_star", "rrt_star": {"seed": 5, "max_iters": 300}}
    a = client.post("/plan", json=req).json()["path"]
    b = client.post("/plan", json=req).json()["path"]
    assert a == b


def test_plan_on_generated_map(client):
    map_id = client.post("/maps", json={"env": "maze", "shape": [13, 13, 7], "seed": 2}).json()["id"]
    body = client.post("/plan", json={"map_id": map_id, "start": [0, 0, 0], "goal": [12, 12, 6]}).json()
    assert body["success"] is True
    assert body["map_id"] == map_id
