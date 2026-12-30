import logging


def test_response_has_request_id_and_timing(client):
    r = client.get("/health")
    assert len(r.headers["X-Request-ID"]) == 12
    assert float(r.headers["X-Process-Time-Ms"]) >= 0


def test_caller_request_id_is_echoed(client):
    r = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"


def test_each_request_is_logged(client, caplog):
    with caplog.at_level(logging.INFO, logger="uav_api.requests"):
        client.get("/maps/nope", headers={"X-Request-ID": "req-1"})
    assert any("req-1 GET /maps/nope 404" in m for m in caplog.messages)
