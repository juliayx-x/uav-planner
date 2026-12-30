import pytest


def test_list_maps(client):
    r = client.get("/maps")
    assert r.status_code == 200
    assert [m["id"] for m in r.json()] == ["empty", "sealed", "wall"]


def test_get_map(client):
    r = client.get("/maps/wall")
    assert r.status_code == 200
    body = r.json()
    assert body["shape"] == [10, 10, 5]
    assert body["source"] == "saved"
    assert body["obstacle_count"] == 46
    assert body["obstacle_fraction"] == 0.092


def test_unknown_map_is_404(client):
    r = client.get("/maps/nope")
    assert r.status_code == 404
    assert "nope" in r.json()["detail"]


def test_generate_map(client):
    r = client.post("/maps", json={"env": "random", "seed": 7, "shape": [20, 20, 8], "density": 0.1})
    assert r.status_code == 201
    body = r.json()
    assert body["id"] == "random_20x20x8_seed7_d10"
    assert body["source"] == "generated"
    assert body["shape"] == [20, 20, 8]
    assert body["obstacle_fraction"] == pytest.approx(0.1, abs=0.01)
    # and it is now listed and fetchable
    assert body["id"] in [m["id"] for m in client.get("/maps").json()]
    assert client.get(f"/maps/{body['id']}").status_code == 200


def test_generating_same_map_twice_returns_200(client):
    req = {"env": "maze", "seed": 1, "shape": [13, 13, 7]}
    assert client.post("/maps", json=req).status_code == 201
    r = client.post("/maps", json=req)
    assert r.status_code == 200
    assert r.json()["id"] == "maze_13x13x7_seed1"


@pytest.mark.parametrize("body", [
    {"env": "volcano"},                                    # unknown map type
    {"env": "maze", "shape": [5, 5, 5]},                   # too small for the generators
    {"env": "maze", "shape": [61, 20, 10]},                # bigger than max_map_dim (60)
    {"env": "random", "density": 0.9},                     # density above 0.6
    {"env": "canyon", "density": 0.2},                     # density on a non-random map
    {"env": "maze", "seed": -1},                           # negative seed
])
def test_invalid_generate_requests_are_422(client, body):
    assert client.post("/maps", json=body).status_code == 422


def test_unconnectable_map_is_422(client, monkeypatch):
    from uav_planner.maps.random_map import RandomMapGenerator

    def never_connected(self, **kwargs):
        raise ValueError("Could not generate a connected map after 10 attempts")

    monkeypatch.setattr(RandomMapGenerator, "generate", never_connected)
    r = client.post("/maps", json={"env": "random", "shape": [20, 20, 8], "seed": 3})
    assert r.status_code == 422
    assert "connected" in r.json()["detail"]


def test_get_obstacles(client):
    r = client.get("/maps/wall/obstacles")
    assert r.status_code == 200
    body = r.json()
    assert body["shape"] == [10, 10, 5]
    obstacles = {tuple(c) for c in body["obstacles"]}
    assert len(obstacles) == 46
    assert all(x == 5 for x, _, _ in obstacles)
    assert (5, 4, 0) not in obstacles   # the gap


def test_obstacles_of_unknown_map_is_404(client):
    assert client.get("/maps/nope/obstacles").status_code == 404
