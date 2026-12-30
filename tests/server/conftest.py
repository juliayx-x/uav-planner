import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app


@pytest.fixture
def maps_dir(tmp_path):
    """A folder with two small saved maps: an empty one and one with a wall."""
    empty = np.zeros((10, 10, 5), dtype=np.uint8)
    wall = np.zeros((10, 10, 5), dtype=np.uint8)
    wall[5, :, :] = 1       # full wall at x=5 ...
    wall[5, 4:6, 0:2] = 0   # ... with one small gap
    np.save(tmp_path / "empty.npy", empty)
    np.save(tmp_path / "wall.npy", wall)
    return tmp_path


@pytest.fixture
def settings(maps_dir):
    return Settings(maps_dir=maps_dir, max_generated_maps=3, max_rrt_iters=5000, max_map_dim=60)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c
