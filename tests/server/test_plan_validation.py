import pytest

BASE = {"map_id": "wall", "start": [0, 0, 0], "goal": [9, 9, 4]}


def plan(client, **changes):
    return client.post("/plan", json={**BASE, **changes})


def test_unknown_map_is_404(client):
    assert plan(client, map_id="nope").status_code == 404


@pytest.mark.parametrize("field, point, reason", [
    ("start", [10, 0, 0], "outside the map"),
    ("goal", [0, 0, 5], "outside the map"),
    ("start", [5, 0, 4], "inside an obstacle"),
    ("goal", [5, 9, 2], "inside an obstacle"),
])
def test_bad_start_or_goal_is_422_with_reason(client, field, point, reason):
    r = plan(client, **{field: point})
    assert r.status_code == 422
    assert reason in r.json()["detail"]
    assert field in r.json()["detail"]


@pytest.mark.parametrize("changes", [
    {"start": [0, 0]},                                   # not 3 coordinates
    {"start": [0, 0, -1]},                               # negative coordinate
    {"start": "origin"},                                 # wrong type
    {"algorithm": "dijkstra"},                           # unknown algorithm
    {"algorithm": "rrt_star", "rrt_star": {"goal_bias": 1.5}},
    {"algorithm": "rrt_star", "rrt_star": {"step_size": 0}},
    {"algorithm": "rrt_star", "rrt_star": {"max_iters": 0}},
])
def test_malformed_requests_are_422(client, changes):
    assert plan(client, **changes).status_code == 422


def test_missing_field_is_422(client):
    assert client.post("/plan", json={"map_id": "wall", "start": [0, 0, 0]}).status_code == 422


def test_rrt_iteration_cap(client):
    # the test settings cap RRT* at 5000 iterations
    r = plan(client, algorithm="rrt_star", rrt_star={"max_iters": 5001})
    assert r.status_code == 422
    assert "5000" in r.json()["detail"]
    assert plan(client, algorithm="rrt_star", rrt_star={"max_iters": 50}).status_code == 200


def test_rrt_params_ignored_for_astar(client):
    # the cap only applies when RRT* actually runs
    assert plan(client, rrt_star={"max_iters": 10**6}).status_code == 200
