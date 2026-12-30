def test_list_maps(client):
    r = client.get("/maps")
    assert r.status_code == 200
    assert [m["id"] for m in r.json()] == ["empty", "wall"]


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
